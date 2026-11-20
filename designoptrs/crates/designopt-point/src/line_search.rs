//! Select finite nonnegative line steps with golden-section refinement or Armijo backtracking.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::PointBounds;
use crate::differentiation::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, DerivativeControls, FirstDerivativeStencil,
    bounded_step_point, calculate_gradient, maximum_step as bounded_maximum, validate_domain,
};
use designopt_core::{DesignOptError, Result};
use nalgebra::Matrix3;
use ndarray::{Array1, ArrayView1};

use crate::evaluation::{CountedObjective, CountedScalar};
use crate::{LineSearchIteration, Objective};

/// Largest magnitude of a valid finite merit in a constrained method.
///
/// A merit view clips larger magnitudes to this value and stores a rejected design above it.
/// A sample at or above this magnitude is therefore a placeholder, not a measured value.
/// A placeholder has no curvature, so a golden-section search does not fit a parabola through it.
pub(crate) const FINITE_MERIT_LIMIT: f64 = 1e100;

/// Select a finite line multiplier with a mutable scalar callback and borrowed line data.
///
/// Inputs are the scalar objective, finite start and direction vectors, and maximum step.
/// Return a `LineSearchResult` with a finite multiplier inside `[0, maximum_step]`.
/// A true `converged` flag accepts the selected step. A false flag rejects it.
/// The local solver reuses only the last actual observation at a matching accepted endpoint.
/// Scalar probes share the solver's hard objective budget. The callback owns its probe domain.
pub trait LineSearch {
    /// Return a selected multiplier and optional trace from the supplied bounded step interval.
    fn search(
        &mut self,
        objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
        direction: ArrayView1<'_, f64>,
        maximum_step: f64,
    ) -> Result<crate::LineSearchResult>;
}

impl<F> LineSearch for F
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

/// Configure expansion, contraction, golden-section refinement, and guarded interpolation.
#[derive(Clone, Debug)]
pub struct GoldenSectionOptions {
    /// Positive separate iteration limit for bracketing and sectioning.
    pub max_iterations: usize,
    /// Positive finite target width relative to the initial sectioning interval.
    pub sectioning_relative_tolerance: f64,
    /// Positive absolute first trial; use the relative factor only when this trial exceeds the maximum.
    pub initial_step: f64,
    /// Initial step as a fraction in `(0, 1]` of the admissible maximum.
    pub initial_step_relative_factor: f64,
    /// Finite expansion/contraction factor greater than one used for bracketing.
    pub bracketing_update_factor: f64,
    /// Section a valid bracket from its sampled middle point. False is the default.
    ///
    /// The default samples two new symmetric golden points inside the bracket and discards the
    /// middle sample. With this switch, a bracket whose middle value is at most both end values
    /// starts from that middle and samples one golden point per iteration in the larger part.
    /// This saves the first sectioning row. The middle is not at a golden position after
    /// bracketing with factor 2, so the first reductions are smaller and the total can differ.
    /// The sample positions and the selected step change.
    pub reuse_bracket_middle: bool,
    /// Keep optional phase, point, scalar, and interval records.
    pub retain_history: bool,
}

impl Default for GoldenSectionOptions {
    /// Return the Python line-search defaults with retained diagnostics.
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
#[derive(Clone, Debug)]
pub struct BacktrackingOptions {
    /// Sufficient-decrease fraction in `(0, 1)` of the linear model decrease.
    pub sufficient_decrease_fraction: f64,
    /// Step contraction multiplier in `(0, 1)`.
    pub step_contraction_factor: f64,
    /// Positive trial limit, excluding the starting scalar.
    pub max_iterations: usize,
    /// Positive finite absolute first trial, limited by the admissible maximum.
    pub initial_step: f64,
    /// Estimate an omitted directional derivative along the line. False is the default.
    ///
    /// The default differences the full gradient with 2n objective rows and projects it on the
    /// direction. With this switch, `backtracking_search` uses phi(t) = f(x + t d) and the
    /// one-sided estimate phi'(0) ~ (4 (phi(h) - phi(0)) - (phi(2h) - phi(0))) / (2h), which costs
    /// two rows. Both estimates have O(h^2) truncation error with different constants, so an
    /// Armijo decision at its margin can change. A segment too short for two distinct probes uses
    /// the full gradient. Solvers that pass the derivative ignore this switch.
    pub line_slope_estimate: bool,
    /// Keep optional evaluated-trial records, including the starting scalar.
    pub retain_history: bool,
}

impl Default for BacktrackingOptions {
    /// Return Python backtracking defaults with retained diagnostics.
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

/// Select a local scalar line-search policy. Golden section is the Python local-method default.
#[derive(Clone, Debug)]
pub enum LineSearchOptions {
    /// Bracket a local minimum, reduce the interval, then try quadratic interpolation.
    GoldenSection(GoldenSectionOptions),
    /// Require a fraction of predicted decrease by shortening a descent step.
    Armijo(BacktrackingOptions),
}

impl Default for LineSearchOptions {
    /// Return the default golden-section policy.
    fn default() -> Self {
        Self::GoldenSection(GoldenSectionOptions::default())
    }
}

impl LineSearchOptions {
    /// Validate the selected line-search controls before model work.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::GoldenSection(options) => options.validate(),
            Self::Armijo(options) => options.validate(),
        }
    }
}

/// Explain why a particular scalar line sample was evaluated or proposed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LineSearchPhase {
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

/// Return a selected scalar line step with interval or sufficient-decrease evidence.
///
/// `converged` describes the line search, not stationarity or global optimization.
/// A budget-interrupted internal search returns its best evaluated point with `converged=false`.
#[derive(Clone, Debug)]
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
    /// Actual search objective calls, excluding a reused start and later solver endpoint verification.
    pub n_evaluations: usize,
    /// Multiplier of the last evaluated line sample, or zero when only the start exists.
    /// This value does not depend on history retention, so a stop decision can read it.
    pub last_trial_step: f64,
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
        }
    }
}

/// Minimize a finite scalar along a nonnegative line with optional interval bounds.
///
/// Inputs are a finite nonempty starting point/direction, a maximum multiplier in [0,+inf],
/// validated options, and an optional finite known starting scalar.
/// Return the evaluated selected step, acceptance flag, actual callback count, and optional trace.
/// Golden section assumes local unimodality. Acceptance requires a strict decrease at the returned step.
/// The final parabola needs three measured samples. Beside a sample of magnitude at least `1e100`, which
/// a constrained merit uses for a rejected or clipped design, the search takes the best sample instead.
/// A final step equal to a sampled step reuses that sample, so the search calls the objective once less.
pub fn golden_section_search(
    objective: &mut dyn Objective,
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
    let mut calls = CountedObjective::new(objective, None);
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
    let mut result = golden_section_counted(&mut calls, &domain, options, value, true)?;
    result.n_evaluations += usize::from(starting_value.is_none());
    Ok(result)
}

/// Perform Armijo backtracking with a finite scalar directional derivative.
///
/// Inputs follow golden_section_search. A supplied derivative is gradient dotted with direction.
/// Omission uses bound-aware finite differences with the known center value: the full gradient
/// by default, or two probes along the line with `line_slope_estimate`.
/// Start at min(initial_step,maximum_step). Accept threshold equality, including equal stored values.
/// Return zero on rejection. An accepted rounded endpoint can equal the start; the solver owns that stop decision.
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
    let mut calls = CountedObjective::new(objective, None);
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
        None if options.line_slope_estimate => line_slope(&mut calls, &domain, value)?,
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
            &mut calls,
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
    let mut result = backtracking_counted(&mut calls, &domain, derivative, options, value, true)?;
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
    let near_value = calls.evaluate(near.view())?.expect("unlimited objective");
    let far_value = calls.evaluate(far.view())?.expect("unlimited objective");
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

/// Validate a custom selection and retain only trusted actual endpoint observations.
pub(crate) fn custom_search_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    callback: &mut dyn LineSearch,
    current_value: f64,
    retain: bool,
) -> Result<ScalarLineSearchResult> {
    let initial_count = calls.counts.objective;
    let mut last: Option<(Array1<f64>, f64)> = None;
    let (selection, exhausted) = {
        let mut scalar = CountedScalar::new(calls, domain.start.len());
        let selection = {
            let mut record = |point: ArrayView1<'_, f64>| {
                let value = scalar.evaluate(point)?;
                last = Some((point.to_owned(), value));
                Ok(value)
            };
            callback.search(
                &mut record,
                domain.start.view(),
                domain.direction.view(),
                domain.maximum_step,
            )
        };
        (selection, scalar.exhausted())
    };
    let mut result = ScalarLineSearchResult {
        step_size: 0.0,
        point: domain.start.clone(),
        objective_value: Some(current_value),
        best_objective_value: current_value,
        best_step_size: 0.0,
        best_point: domain.start.clone(),
        converged: false,
        budget_exhausted: exhausted,
        n_evaluations: calls.counts.objective - initial_count,
        last_trial_step: 0.0,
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
            || record
                .objective_value
                .is_some_and(|value| !value.is_finite())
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
    if result.converged && result.point != *domain.start {
        result.objective_value = last
            .filter(|(point, _)| point == result.point)
            .map(|(_, value)| value);
    } else if result.point != *domain.start {
        result.objective_value = None;
    }
    if retain {
        result.history = selection.iterations;
    }
    Ok(result)
}

/// Retain the best evaluated line point independently of optional phase records.
struct SearchTrace {
    best_step: f64,
    best_value: f64,
    last_step: f64,
    n_evaluations: usize,
    history: Vec<LineSearchIteration>,
    retain: bool,
}

impl SearchTrace {
    /// Initialize known center evidence without invoking the objective.
    fn new(domain: &LineDomain<'_>, value: f64, phase: LineSearchPhase, retain: bool) -> Self {
        let mut trace = Self {
            best_step: 0.0,
            best_value: value,
            last_step: 0.0,
            n_evaluations: 0,
            history: Vec::new(),
            retain,
        };
        let interval = if phase == LineSearchPhase::ZeroLength {
            (0.0, 0.0)
        } else {
            (0.0, domain.maximum_step)
        };
        trace.record(domain, 0.0, Some(value), phase, 0, interval);
        trace
    }

    /// Append an owned sample snapshot when diagnostic retention is enabled.
    fn record(
        &mut self,
        domain: &LineDomain<'_>,
        step: f64,
        value: Option<f64>,
        phase: LineSearchPhase,
        iteration: usize,
        interval: (f64, f64),
    ) {
        if self.retain {
            self.history.push(LineSearchIteration {
                iteration,
                phase,
                step_size: step,
                point: domain.point(step),
                objective_value: value,
                working_interval: interval,
            });
        }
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
        self.record(domain, step, Some(value), phase, iteration, interval);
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
        let Some(value) = calls.evaluate(domain.point(step).view())? else {
            return Ok(None);
        };
        self.n_evaluations += 1;
        self.last_step = step;
        if value < self.best_value {
            self.best_value = value;
            self.best_step = step;
        }
        self.record(domain, step, Some(value), phase, iteration, interval);
        Ok(Some(value))
    }

    /// Return a selected or best evaluated point with independent budget and completion flags.
    fn finish(
        self,
        domain: &LineDomain<'_>,
        selected: Option<(f64, Option<f64>)>,
        converged: bool,
        budget_exhausted: bool,
    ) -> ScalarLineSearchResult {
        let (step, value) = selected.unwrap_or((self.best_step, Some(self.best_value)));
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
            last_trial_step: self.last_step,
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
pub(crate) fn search_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    gradient: &Array1<f64>,
    options: &LineSearchOptions,
    value: f64,
    retain: bool,
) -> Result<ScalarLineSearchResult> {
    match options {
        LineSearchOptions::GoldenSection(options) => {
            golden_section_counted(calls, domain, options, value, retain)
        }
        LineSearchOptions::Armijo(options) => backtracking_counted(
            calls,
            domain,
            gradient.dot(domain.direction),
            options,
            value,
            retain,
        ),
    }
}

/// Bracket, refine, and interpolate a bounded scalar line while retaining best available budget evidence.
fn golden_section_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    options: &GoldenSectionOptions,
    value: f64,
    retain: bool,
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
    // Its stored value is then the final value, and no second callback is needed.
    let known = [(left, f_left), (middle, f_middle), (right, f_right)]
        .into_iter()
        .find(|&(sampled, _)| sampled == step)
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
