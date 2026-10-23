//! Select finite nonnegative line steps with golden-section refinement or Armijo backtracking.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, ArrayView1};

use crate::evaluation::{CountedObjective, CountedScalar};
use crate::{EvaluationCounts, LineSearchIteration, Objective};

/// Select a finite line multiplier with a mutable scalar callback and borrowed line data.
///
/// Inputs are the scalar objective, finite start and direction vectors, and maximum step.
/// Return a `LineSearchResult` with a finite multiplier inside `[0, maximum_step]`.
/// The local solver verifies that endpoint independently. It uses the selected step even
/// when `converged` is false. The flag describes the search, not endpoint acceptance.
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
    /// Evaluate the final interpolated proposal. False returns its scalar as unavailable.
    pub evaluate_final_step: bool,
    /// Initial step as a fraction in `(0, 1]` of the admissible maximum.
    pub initial_step_relative_factor: f64,
    /// Finite expansion/contraction factor greater than one used for bracketing.
    pub bracketing_update_factor: f64,
    /// Keep optional phase, point, scalar, and interval records.
    pub retain_history: bool,
}

impl Default for GoldenSectionOptions {
    /// Return the Python line-search defaults with retained diagnostics.
    fn default() -> Self {
        Self {
            max_iterations: 20,
            sectioning_relative_tolerance: 0.1,
            evaluate_final_step: true,
            initial_step_relative_factor: 0.01,
            bracketing_update_factor: 2.0,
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
    /// Keep optional evaluated-trial records, including the starting scalar.
    pub retain_history: bool,
}

impl Default for BacktrackingOptions {
    /// Return Python backtracking defaults with retained diagnostics.
    fn default() -> Self {
        Self {
            sufficient_decrease_fraction: 0.3,
            step_contraction_factor: 0.707,
            max_iterations: 30,
            retain_history: true,
        }
    }
}

impl BacktrackingOptions {
    /// Validate positive trial count and finite fractions strictly between zero and one.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0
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
    /// Selected scalar, unavailable only for an unevaluated final interpolation proposal.
    pub objective_value: Option<f64>,
    /// Lowest verified line scalar. Custom searches compare the starting and selected endpoints only.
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

/// Minimize a finite scalar along one finite nonnegative line interval.
///
/// Supply matching nonempty finite start/direction vectors and a finite nonnegative maximum step.
/// Their endpoint must be finite. An optional finite starting scalar must equal the objective there.
/// Return the selected point, scalar, phase trace, counts, and interval-completion evidence.
/// Assume a locally unimodal scalar during interval refinement. Multimodal or noisy values can
/// discard a better region. Guarded quadratic interpolation fits a parabola through retained samples.
/// Invalid input and nonfinite callback values return `Err`.
pub fn golden_section_search(
    objective: &mut dyn Objective,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    options: &GoldenSectionOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    options.validate()?;
    validate_line(starting_point, direction, maximum_step, starting_value)?;
    let start = starting_point.to_owned();
    let direction = direction.to_owned();
    let mut calls = CountedObjective {
        objective,
        limit: None,
        counts: EvaluationCounts::default(),
    };
    let initial = match starting_value {
        Some(value) => value,
        None => calls.evaluate(&start)?.expect("unlimited objective"),
    };
    let initial_calls = usize::from(starting_value.is_none());
    let domain = LineDomain {
        start: &start,
        direction: &direction,
        maximum_step,
        bounds: None,
    };
    let mut result = golden_section_counted(&mut calls, &domain, options, initial, true)?;
    result.n_evaluations += initial_calls;
    Ok(result)
}

/// Require strict finite Armijo decrease along a supplied gradient and nonnegative line interval.
///
/// Inputs follow `golden_section_search`; `gradient` must have one finite derivative per coordinate.
/// Supplying the gradient avoids unbounded numerical probes for callbacks with a restricted domain.
/// Return zero when no trial passes strict improvement and sufficient decrease.
/// The test uses the actual rounded displacement, not only the proposed scalar multiplier.
/// Invalid inputs and nonfinite callback values return `Err`.
#[allow(clippy::too_many_arguments)]
pub fn backtracking_search(
    objective: &mut dyn Objective,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    gradient: ArrayView1<'_, f64>,
    options: &BacktrackingOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    options.validate()?;
    validate_line(starting_point, direction, maximum_step, starting_value)?;
    if gradient.len() != starting_point.len() || gradient.iter().any(|g| !g.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "line-search gradient must have the same finite dimension as the start".into(),
        ));
    }
    let start = starting_point.to_owned();
    let direction = direction.to_owned();
    let mut calls = CountedObjective {
        objective,
        limit: None,
        counts: EvaluationCounts::default(),
    };
    let initial = match starting_value {
        Some(value) => value,
        None => calls.evaluate(&start)?.expect("unlimited objective"),
    };
    let domain = LineDomain {
        start: &start,
        direction: &direction,
        maximum_step,
        bounds: None,
    };
    let mut result = backtracking_counted(
        &mut calls,
        &domain,
        &gradient.to_owned(),
        options,
        initial,
        true,
    )?;
    result.n_evaluations += usize::from(starting_value.is_none());
    Ok(result)
}

/// Define one finite line ray and optional box clipping for high-level local solvers.
pub(crate) struct LineDomain<'a> {
    pub(crate) start: &'a Array1<f64>,
    pub(crate) direction: &'a Array1<f64>,
    pub(crate) maximum_step: f64,
    pub(crate) bounds: Option<&'a DesignBox>,
}

impl LineDomain<'_> {
    /// Generate one finite line point and remove last-bit bound excursions when bounds are supplied.
    fn point(&self, step: f64) -> Array1<f64> {
        Array1::from_iter((0..self.start.len()).map(|i| {
            let x = self.start[i] + step * self.direction[i];
            self.bounds
                .map_or(x, |bounds| x.clamp(bounds.lower()[i], bounds.upper()[i]))
        }))
    }
}

/// Validate a custom selection while retaining only solver-verified starting endpoint evidence.
pub(crate) fn custom_search_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    callback: &mut dyn LineSearch,
    current_value: f64,
    retain: bool,
) -> Result<ScalarLineSearchResult> {
    let initial_count = calls.counts.objective;
    let (selection, exhausted) = {
        let mut scalar = CountedScalar::new(calls, domain.start.len());
        let selection = callback.search(
            &mut scalar,
            domain.start.view(),
            domain.direction.view(),
            domain.maximum_step,
        );
        (selection, scalar.exhausted())
    };
    let count = calls.counts.objective - initial_count;
    let mut result = ScalarLineSearchResult {
        step_size: 0.0,
        point: domain.start.clone(),
        objective_value: Some(current_value),
        best_objective_value: current_value,
        best_step_size: 0.0,
        best_point: domain.start.clone(),
        converged: false,
        budget_exhausted: exhausted,
        n_evaluations: count,
        history: Vec::new(),
    };
    // An interrupted callback did not complete a verified selection. Keep the accepted design.
    if exhausted {
        return Ok(result);
    }
    let selection = selection?;
    let allowance = 32.0 * f64::EPSILON * domain.maximum_step.max(1.0);
    if !selection.step_size.is_finite()
        || selection.step_size < -allowance
        || (selection.step_size > domain.maximum_step
            && selection.step_size - domain.maximum_step > allowance)
    {
        return Err(DesignOptError::InvalidInput(
            "custom line-search step_size must lie in [0, maximum_step]".into(),
        ));
    }
    // Supplied diagnostics never establish the returned endpoint scalar or objective-call count.
    for record in &selection.iterations {
        if !record.step_size.is_finite()
            || record.point.len() != domain.start.len()
            || record.point.iter().any(|x| !x.is_finite())
            || record
                .objective_value
                .is_some_and(|value| !value.is_finite())
            || !record.working_interval.0.is_finite()
            || !record.working_interval.1.is_finite()
            || record.working_interval.0 > record.working_interval.1
        {
            return Err(DesignOptError::InvalidInput(
                "custom line-search trace requires finite steps, optional finite scalars, matching points, and ordered finite intervals"
                    .into(),
            ));
        }
    }
    result.step_size = selection.step_size.clamp(0.0, domain.maximum_step);
    result.point = domain.point(result.step_size);
    result.objective_value = None;
    result.converged = selection.converged;
    if retain {
        result.history = selection.iterations;
    }
    Ok(result)
}

/// Retain the best evaluated line point independently of optional phase records.
struct SearchTrace {
    best_step: f64,
    best_value: f64,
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
        let Some(value) = calls.evaluate(&domain.point(step))? else {
            return Ok(None);
        };
        self.n_evaluations += 1;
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
            history: self.history,
        }
    }
}

/// Validate finite line coordinates, scalar limits, and a supplied center before model work.
fn validate_line(
    start: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum: f64,
    center: Option<f64>,
) -> Result<()> {
    if start.is_empty()
        || start.len() != direction.len()
        || !maximum.is_finite()
        || maximum < 0.0
        || center.is_some_and(|value| !value.is_finite())
        || start
            .iter()
            .zip(direction)
            .any(|(&x, &d)| !x.is_finite() || !d.is_finite() || !(x + maximum * d).is_finite())
    {
        return Err(DesignOptError::InvalidInput("line search requires nonempty matching finite vectors, finite endpoints, and a nonnegative finite maximum step".into()));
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
        LineSearchOptions::Armijo(options) => {
            backtracking_counted(calls, domain, gradient, options, value, retain)
        }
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
        return Ok(trace.finish(domain, Some((0.0, Some(value))), true, false));
    }
    let ratio = (3.0 - 5.0_f64.sqrt()) / 2.0;
    let mut left = 0.0;
    let mut right = (options.initial_step_relative_factor * maximum)
        .max(f64::from_bits(1))
        .min(maximum);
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
    let mut bracketed = false;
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
            bracketed = true;
            break;
        }
    }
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
    let step =
        quadratic_vertex([left, middle, right], [f_left, f_middle, f_right]).clamp(left, right);
    let completed = bracketed && right - left <= tolerance;
    if options.evaluate_final_step {
        let Some(_) = trace.sample(
            calls,
            domain,
            step,
            LineSearchPhase::QuadraticInterpolation,
            0,
            (left, right),
        )?
        else {
            return Ok(trace.finish(domain, None, false, true));
        };
        // Keep the best evaluated scalar if interpolation fails to improve a retained sample.
        Ok(trace.finish(domain, None, completed, false))
    } else {
        trace.record(
            domain,
            step,
            None,
            LineSearchPhase::QuadraticInterpolation,
            0,
            (left, right),
        );
        Ok(trace.finish(domain, Some((step, None)), completed, false))
    }
}

/// Fit a scaled three-point parabola, falling back to the best sampled scalar for unresolved curvature.
fn quadratic_vertex(steps: [f64; 3], values: [f64; 3]) -> f64 {
    let best = (0..3)
        .min_by(|&a, &b| values[a].total_cmp(&values[b]))
        .expect("three samples");
    let origin = steps[1];
    let width = (steps[0] - origin).abs().max((steps[2] - origin).abs());
    if width == 0.0 || !width.is_finite() {
        return steps[best];
    }
    let a = (steps[0] - origin) / width;
    let c = (steps[2] - origin) / width;
    if a == 0.0 || c == 0.0 || a == c || a.abs().min(c.abs()) < 1e-12 {
        return steps[best];
    }
    let left_slope = (values[0] - values[1]) / a;
    let right_slope = (values[2] - values[1]) / c;
    let curvature = (right_slope - left_slope) / (c - a);
    let linear = left_slope - curvature * a;
    let coefficient_scale = values[1].abs().max(linear.abs()).max(curvature.abs());
    if !curvature.is_finite() || curvature <= 10.0 * f64::EPSILON * coefficient_scale {
        return steps[best];
    }
    let vertex = origin + width * (-linear / (2.0 * curvature));
    if vertex.is_finite() {
        vertex
    } else {
        steps[best]
    }
}

/// Shorten a feasible direction until strict improvement and actual-displacement Armijo decrease pass.
fn backtracking_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    gradient: &Array1<f64>,
    options: &BacktrackingOptions,
    value: f64,
    retain: bool,
) -> Result<ScalarLineSearchResult> {
    let mut trace = SearchTrace::new(
        domain,
        value,
        LineSearchPhase::Backtracking,
        retain && options.retain_history,
    );
    let mut step = domain.maximum_step;
    for iteration in 1..=options.max_iterations {
        let point = domain.point(step);
        if point == *domain.start {
            break;
        }
        let predicted = gradient.dot(&(&point - domain.start));
        if !predicted.is_finite() || predicted >= 0.0 {
            break;
        }
        let Some(trial) = trace.sample(
            calls,
            domain,
            step,
            LineSearchPhase::Backtracking,
            iteration,
            (0.0, step),
        )?
        else {
            return Ok(trace.finish(domain, None, false, true));
        };
        if trial < value && trial <= value + options.sufficient_decrease_fraction * predicted {
            return Ok(trace.finish(domain, Some((step, Some(trial))), true, false));
        }
        step *= options.step_contraction_factor;
    }
    Ok(trace.finish(domain, Some((0.0, Some(value))), false, false))
}
