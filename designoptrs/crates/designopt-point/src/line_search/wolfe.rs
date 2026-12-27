//! Wolfe searches for smooth objectives. The parent module explains the acceptance tests.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    LineDomain, LineSearchPhase, ScalarLineSearchResult, SearchTrace, bounded_maximum,
    search_with_evaluator, validate_domain, validate_line,
};
use crate::evaluation::CountedScalar;
use crate::merit::ObjectiveEvaluator;
use crate::{Gradient, Objective, PointBounds};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1};
use num_rational::BigRational;
use num_traits::ToPrimitive;

/// Evidence that accepted a trial. The order of tests selects the first applicable reason.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum WolfeAcceptance {
    /// Sufficient decrease and an absolute slope below the curvature limit.
    StrongWolfe,
    /// Sufficient decrease and a slope at or above the curvature lower bound.
    Wolfe,
    /// The relaxed value test and both slope limits passed.
    ApproximateWolfe,
    /// Sufficient decrease at the first box boundary, without the required curvature.
    BoundEndpoint,
}

impl WolfeAcceptance {
    /// Every reason, in declaration order.
    pub const ALL: [Self; 4] = [
        Self::StrongWolfe,
        Self::Wolfe,
        Self::ApproximateWolfe,
        Self::BoundEndpoint,
    ];

    /// Return the shared result name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrongWolfe => "strong-wolfe",
            Self::Wolfe => "wolfe",
            Self::ApproximateWolfe => "approximate-wolfe",
            Self::BoundEndpoint => "bound-endpoint",
        }
    }
}
designopt_core::assert_choice_names!(WolfeAcceptance);

/// Controls for [`strong_wolfe_search`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct StrongWolfeOptions {
    /// Armijo fraction c1 in (0, c2). Default: `1e-4`.
    pub sufficient_decrease_fraction: f64,
    /// Curvature fraction c2 in (c1, 1). Default: `0.9`. Use `0.1` for conjugate gradients.
    pub curvature_fraction: f64,
    /// Finite positive first trial, clipped to the step limit. Default: `1.0`.
    pub initial_step: f64,
    /// Positive maximum number of trials after the start. Default: `40`.
    pub max_iterations: usize,
    /// Keep the full trace. False keeps only the decision and final trial. Default: `true`.
    pub retain_history: bool,
}

impl Default for StrongWolfeOptions {
    fn default() -> Self {
        Self {
            sufficient_decrease_fraction: 1e-4,
            curvature_fraction: 0.9,
            initial_step: 1.0,
            max_iterations: 40,
            retain_history: true,
        }
    }
}

impl StrongWolfeOptions {
    /// Check the controls before evaluating the line.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        validate_controls(
            self.sufficient_decrease_fraction,
            self.curvature_fraction,
            self.initial_step,
            self.max_iterations,
        )
    }
}

/// Controls for [`approximate_wolfe_search`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct ApproximateWolfeOptions {
    /// Armijo fraction c1 in (0, 0.5), smaller than c2. Default: `1e-4`.
    pub sufficient_decrease_fraction: f64,
    /// Curvature fraction c2 in (c1, 1). Default: `0.9`.
    pub curvature_fraction: f64,
    /// Finite positive first trial, clipped to the step limit. Default: `1.0`.
    pub initial_step: f64,
    /// Positive maximum number of trials after the start. Default: `40`.
    pub max_iterations: usize,
    /// Keep the full trace. False keeps only the decision and final trial. Default: `true`.
    pub retain_history: bool,
    /// Maximum increase as a finite nonnegative fraction of the absolute start value.
    /// Default: `1e-6`.
    pub relative_value_tolerance: f64,
}

impl Default for ApproximateWolfeOptions {
    fn default() -> Self {
        Self {
            sufficient_decrease_fraction: 1e-4,
            curvature_fraction: 0.9,
            initial_step: 1.0,
            max_iterations: 40,
            retain_history: true,
            relative_value_tolerance: 1e-6,
        }
    }
}

impl ApproximateWolfeOptions {
    /// Check the controls before evaluating the line.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if self.sufficient_decrease_fraction >= 0.5 {
            return Err(DesignOptError::InvalidInput(
                "sufficient_decrease_fraction must be below 0.5".into(),
            ));
        }
        if !self.relative_value_tolerance.is_finite() || self.relative_value_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "relative_value_tolerance must be finite and nonnegative".into(),
            ));
        }
        validate_controls(
            self.sufficient_decrease_fraction,
            self.curvature_fraction,
            self.initial_step,
            self.max_iterations,
        )
    }
}

fn validate_controls(c1: f64, c2: f64, step: f64, max_iterations: usize) -> Result<()> {
    if !(0.0 < c1 && c1 < c2 && c2 < 1.0) {
        return Err(DesignOptError::InvalidInput(
            "expected 0 < sufficient_decrease_fraction < curvature_fraction < 1".into(),
        ));
    }
    if !step.is_finite() || step <= 0.0 || max_iterations == 0 {
        return Err(DesignOptError::InvalidInput(
            "initial_step must be finite and positive and max_iterations must be positive".into(),
        ));
    }
    Ok(())
}

/// Controls retained as evidence for one Wolfe search.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(untagged)]
pub enum WolfeOptions {
    /// Moré and Thuente's absolute slope test.
    Strong(StrongWolfeOptions),
    /// Hager and Zhang's ordinary or approximate Wolfe test.
    Approximate(ApproximateWolfeOptions),
}

/// Value and slope thresholds for inspecting a retained Wolfe search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WolfeLimits {
    /// Smallest slope that satisfies curvature.
    pub slope_lower: f64,
    /// Largest allowed slope. Ordinary Wolfe only has a lower limit.
    pub slope_upper: Option<f64>,
    /// Largest relaxed objective change. None means use [`WolfeOptions::armijo_change`].
    pub relaxed_change: Option<f64>,
}

impl WolfeOptions {
    /// Return the Armijo limit on the objective change at a nonnegative finite step.
    ///
    /// The starting slope must be finite and negative. Overflow gives negative infinity.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls, slope or step.
    pub fn armijo_change(self, starting_slope: f64, step: f64) -> Result<f64> {
        self.validate()?;
        if !starting_slope.is_finite() || starting_slope >= 0.0 || !step.is_finite() || step < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "Armijo limits require a finite negative starting slope and a finite nonnegative step".into(),
            ));
        }
        Ok(upper_limit(
            self.common().sufficient_decrease_fraction,
            starting_slope,
            step,
        ))
    }

    /// Return the limits for the test that decided the search.
    ///
    /// Supply the finite starting value, negative starting slope and recorded acceptance condition.
    /// A rejected Hager-Zhang search shows the relaxed limits. A bound can waive curvature.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls, nonfinite limits or inconsistent evidence.
    pub fn limits(
        self,
        starting_value: f64,
        starting_slope: f64,
        acceptance: Option<WolfeAcceptance>,
    ) -> Result<WolfeLimits> {
        self.validate()?;
        if !starting_value.is_finite() || !starting_slope.is_finite() || starting_slope >= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "Wolfe limits require a finite starting value and a finite negative starting slope"
                    .into(),
            ));
        }
        let controls = self.common();
        let allowance = self.allowance(starting_value)?;
        let slope_lower = -upper_limit(controls.curvature_fraction, -starting_slope, 1.0);
        let (slope_upper, relaxed_change) = match (self, acceptance) {
            (
                Self::Strong(_),
                None | Some(WolfeAcceptance::StrongWolfe | WolfeAcceptance::BoundEndpoint),
            ) => (Some(-slope_lower), None),
            (
                Self::Approximate(_),
                Some(WolfeAcceptance::Wolfe | WolfeAcceptance::BoundEndpoint),
            ) => (None, None),
            (Self::Approximate(_), None | Some(WolfeAcceptance::ApproximateWolfe)) => {
                let upper = upper_limit(
                    2.0 * controls.sufficient_decrease_fraction - 1.0,
                    starting_slope,
                    1.0,
                );
                (Some(upper), allowance)
            }
            _ => {
                return Err(DesignOptError::InvalidInput(
                    "acceptance_condition does not match the Wolfe search options".into(),
                ));
            }
        };
        Ok(WolfeLimits {
            slope_lower,
            slope_upper,
            relaxed_change,
        })
    }

    fn allowance(self, starting_value: f64) -> Result<Option<f64>> {
        let Self::Approximate(options) = self else {
            return Ok(None);
        };
        let change = upper_limit(options.relative_value_tolerance, starting_value.abs(), 1.0);
        if !change.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "relative_value_tolerance gives a nonfinite allowance".into(),
            ));
        }
        Ok(Some(change))
    }

    fn validate(self) -> Result<()> {
        match self {
            Self::Strong(o) => o.validate(),
            Self::Approximate(o) => o.validate(),
        }
    }

    fn common(self) -> StrongWolfeOptions {
        match self {
            Self::Strong(o) => o,
            Self::Approximate(o) => StrongWolfeOptions {
                sufficient_decrease_fraction: o.sufficient_decrease_fraction,
                curvature_fraction: o.curvature_fraction,
                initial_step: o.initial_step,
                max_iterations: o.max_iterations,
                retain_history: o.retain_history,
            },
        }
    }
}

/// Find a strong Wolfe step by Moré-Thuente interpolation.
///
/// The line and starting value follow [`super::golden_section_search`]. The gradient returns one
/// finite derivative per coordinate. A known finite starting slope saves a gradient call.
/// A nonfinite trial value is rejected without a gradient. A step cap alone never relaxes curvature.
///
/// # Errors
///
/// `InvalidInput` for an invalid line, start, slope or options. `Evaluation` for an invalid gradient.
/// Errors from the supplied functions pass through.
#[allow(clippy::too_many_arguments)]
pub fn strong_wolfe_search(
    objective: &mut dyn Objective,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    trial_gradient: &mut dyn Gradient,
    directional_derivative: Option<f64>,
    options: &StrongWolfeOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    standalone(
        objective,
        starting_point,
        direction,
        maximum_step,
        bounds,
        trial_gradient,
        directional_derivative,
        WolfeOptions::Strong(*options),
        starting_value,
    )
}

/// Search an evaluator merit with [`strong_wolfe_search`] and retain the accepted decomposition.
///
/// The gradient differentiates the complete merit. All other arguments follow the scalar search.
///
/// # Errors
///
/// Propagates evaluator, gradient and line-search errors.
#[allow(clippy::too_many_arguments)]
pub fn strong_wolfe_search_with_evaluator(
    evaluator: &mut ObjectiveEvaluator<'_, '_>,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    trial_gradient: &mut dyn Gradient,
    directional_derivative: Option<f64>,
    options: &StrongWolfeOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    search_with_evaluator(evaluator, |calls| {
        let mut objective = CountedScalar::new(calls, starting_point.len());
        standalone(
            &mut objective,
            starting_point,
            direction,
            maximum_step,
            bounds,
            trial_gradient,
            directional_derivative,
            WolfeOptions::Strong(*options),
            starting_value,
        )
    })
}

/// Find a Wolfe or approximate Wolfe step by the Hager-Zhang double secant method.
///
/// The line and starting value follow [`super::golden_section_search`]. The gradient returns one
/// finite derivative per coordinate. A known finite starting slope saves a gradient call.
/// A nonfinite trial value is rejected without a gradient. A step cap alone never relaxes curvature.
///
/// # Errors
///
/// `InvalidInput` for an invalid line, start, slope or options. `Evaluation` for an invalid gradient.
/// Errors from the supplied functions pass through.
#[allow(clippy::too_many_arguments)]
pub fn approximate_wolfe_search(
    objective: &mut dyn Objective,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    trial_gradient: &mut dyn Gradient,
    directional_derivative: Option<f64>,
    options: &ApproximateWolfeOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    standalone(
        objective,
        starting_point,
        direction,
        maximum_step,
        bounds,
        trial_gradient,
        directional_derivative,
        WolfeOptions::Approximate(*options),
        starting_value,
    )
}

/// Search an evaluator merit with [`approximate_wolfe_search`] and retain the accepted decomposition.
///
/// The gradient differentiates the complete merit. All other arguments follow the scalar search.
///
/// # Errors
///
/// Propagates evaluator, gradient and line-search errors.
#[allow(clippy::too_many_arguments)]
pub fn approximate_wolfe_search_with_evaluator(
    evaluator: &mut ObjectiveEvaluator<'_, '_>,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    trial_gradient: &mut dyn Gradient,
    directional_derivative: Option<f64>,
    options: &ApproximateWolfeOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    search_with_evaluator(evaluator, |calls| {
        let mut objective = CountedScalar::new(calls, starting_point.len());
        standalone(
            &mut objective,
            starting_point,
            direction,
            maximum_step,
            bounds,
            trial_gradient,
            directional_derivative,
            WolfeOptions::Approximate(*options),
            starting_value,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn standalone(
    objective: &mut dyn Objective,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    trial_gradient: &mut dyn Gradient,
    directional_derivative: Option<f64>,
    options: WolfeOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    options.validate()?;
    validate_line(starting_point, direction, maximum_step, starting_value)?;
    validate_domain(starting_point, bounds)?;
    if directional_derivative.is_some_and(|s| !s.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "directional_derivative must be finite".into(),
        ));
    }
    let start = starting_point.to_owned();
    let direction = direction.to_owned();
    let maximum_step =
        maximum_step.min(bounds.map_or(f64::INFINITY, |b| bounded_maximum(&start, &direction, b)));
    let domain = LineDomain {
        start: &start,
        direction: &direction,
        maximum_step,
        bounds,
        snap_faces: false,
    };
    // An ObjectiveGradient may call the supplied scalar. These probes cost work
    // but do not consume the line search's iteration limit.
    let mut scalar_probes = 0;
    let mut scalar = |point: ArrayView1<'_, f64>| {
        scalar_probes += 1;
        objective.evaluate(point)
    };
    let value = match starting_value {
        Some(v) => v,
        None => scalar.evaluate(start.view())?,
    };
    if !value.is_finite() {
        return Err(DesignOptError::InvalidInput(
            "a Wolfe search needs a finite starting_value".into(),
        ));
    }
    let slope = match directional_derivative {
        Some(s) => s,
        None => directional_slope(
            &trial_gradient.evaluate_with_objective(&mut scalar, start.view())?,
            &direction,
        )?,
    };
    let mut result = run(&domain, options, value, slope, true, &mut |point| {
        let v = scalar.evaluate(point.view())?;
        let derivative = if v.is_finite() {
            Some(directional_slope(
                &trial_gradient.evaluate_with_objective(&mut scalar, point.view())?,
                &direction,
            )?)
        } else {
            None
        };
        Ok(Some(Observation {
            value: v,
            slope: derivative,
        }))
    })?;
    result.n_evaluations = scalar_probes;
    if directional_derivative.is_none() {
        *result.n_gradient_evaluations.get_or_insert(0) += 1;
    }
    Ok(result)
}

pub(super) fn directional_slope(gradient: &Array1<f64>, direction: &Array1<f64>) -> Result<f64> {
    if gradient.len() != direction.len() || !gradient.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "trial_gradient must return one finite value per variable".into(),
        ));
    }
    let slope = gradient.dot(direction);
    if !slope.is_finite() {
        return Err(DesignOptError::Evaluation(
            "directional derivative must be finite".into(),
        ));
    }
    Ok(slope)
}

/// A barrier trial has no derivative. A budget denial produces no observation at all.
pub(super) struct Observation {
    pub(super) value: f64,
    pub(super) slope: Option<f64>,
}
type Probe<'a> = dyn FnMut(&Array1<f64>) -> Result<Option<Observation>> + 'a;

#[derive(Clone, Copy)]
struct Sample {
    step: f64,
    value: f64,
    slope: f64,
}

/// Return an upper limit without losing a tiny slope before multiplying by a large step.
fn upper_limit(factor: f64, value: f64, step: f64) -> f64 {
    let product = factor * value;
    let limit = step * product;
    if product.abs() > f64::MIN_POSITIVE && limit.abs() > f64::MIN_POSITIVE {
        return limit;
    }
    if factor == 0.0 || value == 0.0 || step == 0.0 {
        return limit;
    }
    // A subnormal product can round up to the smallest normal float. Recover the exact
    // threshold from the inputs and round inward so a missed test cannot pass.
    let rational = |x: f64| BigRational::from_float(x).expect("finite Wolfe inputs");
    let exact = rational(factor) * rational(value) * rational(step);
    let limit = exact.to_f64().expect("bounded product near underflow");
    if rational(limit) > exact {
        limit.next_down()
    } else {
        limit
    }
}

struct Search<'a, 'b> {
    domain: &'a LineDomain<'a>,
    evaluate: &'a mut Probe<'b>,
    start: Sample,
    controls: StrongWolfeOptions,
    allowance: Option<f64>,
    bound_step: f64,
    armijo_slope: f64,
    trace: SearchTrace,
    gradient_calls: usize,
    accepted: Option<WolfeAcceptance>,
    exhausted: bool,
}

pub(super) fn run(
    domain: &LineDomain<'_>,
    options: WolfeOptions,
    value: f64,
    slope: f64,
    retain: bool,
    evaluate: &mut Probe<'_>,
) -> Result<ScalarLineSearchResult> {
    if !slope.is_finite() || !value.is_finite() {
        return Err(DesignOptError::InvalidInput(
            "a Wolfe search needs a finite starting value and slope".into(),
        ));
    }
    let controls = options.common();
    let allowance = options.allowance(value)?;
    let mut trace = SearchTrace::new(
        domain,
        value,
        LineSearchPhase::Start,
        retain && controls.retain_history,
    );
    if let Some(first) = trace.history.first_mut() {
        first.directional_derivative = Some(slope);
    }
    let mut search = Search {
        domain,
        evaluate,
        start: Sample {
            step: 0.0,
            value,
            slope,
        },
        controls,
        allowance,
        bound_step: domain.bounds.map_or(f64::INFINITY, |b| {
            bounded_maximum(domain.start, domain.direction, b)
        }),
        armijo_slope: slope * controls.sufficient_decrease_fraction,
        trace,
        gradient_calls: 0,
        accepted: None,
        exhausted: false,
    };
    if domain.maximum_step > 0.0 && slope < 0.0 && domain.direction.iter().any(|d| *d != 0.0) {
        match options {
            WolfeOptions::Strong(_) => search.more_thuente()?,
            WolfeOptions::Approximate(_) => search.hager_zhang()?,
        }
    }
    let accepted = search.accepted.is_some();
    let selected = search
        .trace
        .latest
        .as_ref()
        .filter(|_| accepted)
        .map_or((0.0, Some(value)), |r| (r.step_size, r.objective_value));
    let mut result = search
        .trace
        .finish(domain, Some(selected), accepted, search.exhausted);
    result.n_gradient_evaluations = Some(search.gradient_calls);
    result.wolfe_options = Some(options);
    result.acceptance_condition = search.accepted;
    Ok(result)
}

impl Search<'_, '_> {
    fn armijo_change(&self, step: f64) -> f64 {
        upper_limit(
            self.controls.sufficient_decrease_fraction,
            self.start.slope,
            step,
        )
    }

    fn sufficient_decrease(&self, step: f64, value: f64) -> bool {
        if value >= self.start.value {
            return false;
        }
        let change = value - self.start.value;
        if change.is_finite() {
            change <= self.armijo_change(step)
        } else {
            // Opposite signs can overflow both sides. Halve first so two infinities never tie.
            value / 2.0 - self.start.value / 2.0 <= self.armijo_change(step / 2.0)
        }
    }

    /// Return a rejected sample for refinement. None ends the search.
    fn probe(
        &mut self,
        step: f64,
        interval: (f64, f64),
        phase: LineSearchPhase,
    ) -> Result<Option<Sample>> {
        if self.trace.n_evaluations >= self.controls.max_iterations
            || !step.is_finite()
            || step <= 0.0
            || step > self.domain.maximum_step
        {
            return Ok(None);
        }
        let point = self.domain.point(step);
        if point == *self.domain.start || !point.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let Some(Observation { value, slope }) = (self.evaluate)(&point)? else {
            self.exhausted = true;
            return Ok(None);
        };
        self.trace.n_evaluations += 1;
        self.trace.last_step = step;
        if value.is_finite() && value < self.trace.best_value {
            self.trace.best_value = value;
            self.trace.best_step = step;
        }
        let record = crate::LineSearchIteration {
            iteration: self.trace.n_evaluations,
            phase,
            step_size: step,
            point,
            objective_value: Some(value),
            working_interval: interval,
            directional_derivative: slope,
        };
        if self.trace.retain {
            self.trace.history.push(record.clone());
        }
        self.trace.latest = Some(record);
        let Some(slope) = slope else {
            return Ok(Some(Sample {
                step,
                value: f64::INFINITY,
                slope: f64::NAN,
            }));
        };
        self.gradient_calls += 1;
        let decrease = self.sufficient_decrease(step, value);
        // Negating the upper limit on the slope magnitude rounds the lower limit inward.
        let lower = -upper_limit(self.controls.curvature_fraction, -self.start.slope, 1.0);
        self.accepted = match self.allowance {
            None if decrease && slope.abs() <= -lower => Some(WolfeAcceptance::StrongWolfe),
            Some(_) if decrease && slope >= lower => Some(WolfeAcceptance::Wolfe),
            Some(limit)
                if slope >= lower
                    && value - self.start.value <= limit
                    && slope
                        <= upper_limit(
                            2.0 * self.controls.sufficient_decrease_fraction - 1.0,
                            self.start.slope,
                            1.0,
                        ) =>
            {
                Some(WolfeAcceptance::ApproximateWolfe)
            }
            _ if step == self.bound_step && decrease => Some(WolfeAcceptance::BoundEndpoint),
            _ => None,
        };
        Ok(self
            .accepted
            .is_none()
            .then_some(Sample { step, value, slope }))
    }

    /// Refine the interval using the four interpolation cases of Moré and Thuente.
    fn more_thuente(&mut self) -> Result<()> {
        let mut best = self.start;
        let mut other: Option<Sample> = None;
        let maximum = self.domain.maximum_step;
        let mut step = self.controls.initial_step.min(maximum);
        let mut auxiliary = true;
        let (mut previous_width, mut older_width) = (f64::INFINITY, f64::INFINITY);
        loop {
            let (interval, phase) = match other {
                None => ((best.step, maximum), LineSearchPhase::Bracketing),
                Some(b) => (
                    (best.step.min(b.step), best.step.max(b.step)),
                    LineSearchPhase::Interpolation,
                ),
            };
            let Some(trial) = self.probe(step, interval, phase)? else {
                return Ok(());
            };
            // Switch from the Armijo residual to the original line only once.
            if trial.slope >= 0.0 && self.sufficient_decrease(step, trial.value) {
                auxiliary = false;
            }
            let residual = |sample: Sample| {
                if auxiliary {
                    Sample {
                        step: sample.step,
                        value: sample.value - self.armijo_change(sample.step),
                        slope: sample.slope - self.armijo_slope,
                    }
                } else {
                    sample
                }
            };
            let a = residual(best);
            let t = residual(trial);
            let width = step - a.step;
            let cubic = cubic_minimum(a, t);
            let secant = secant(a, t);
            let mut proposal;
            if t.value > a.value || !t.value.is_finite() {
                // Higher value. The quadratic matches both values and the slope at a.
                let curvature = (t.value - a.value) / width - a.slope;
                let vertex = if curvature == 0.0 {
                    f64::NAN
                } else {
                    a.step - 0.5 * width * (a.slope / curvature)
                };
                proposal = if (cubic - a.step).abs() < (vertex - a.step).abs() {
                    cubic
                } else {
                    0.5 * (cubic + vertex)
                };
                other = Some(trial);
            } else if (t.slope < 0.0) != (a.slope < 0.0) {
                // Opposite slopes bracket a minimum. Prefer the larger move from t.
                proposal = if (cubic - step).abs() >= (secant - step).abs() {
                    cubic
                } else {
                    secant
                };
                other = Some(best);
                best = trial;
            } else {
                if t.slope.abs() < a.slope.abs() {
                    // Extrapolate farther to find a bracket. Inside one, stay closer to t.
                    proposal = secant;
                    if cubic.is_finite()
                        && (cubic > step) == (width > 0.0)
                        && ((cubic - step).abs() < (secant - step).abs()) == other.is_some()
                    {
                        proposal = cubic;
                    }
                    if let Some(b) = other {
                        let limit = step + 0.66 * (b.step - step);
                        proposal = if width > 0.0 {
                            proposal.min(limit)
                        } else {
                            proposal.max(limit)
                        };
                    }
                } else if let Some(b) = other {
                    proposal = cubic_minimum(t, residual(b));
                } else {
                    proposal = step + 4.0 * width;
                }
                best = trial;
            }
            if let Some(b) = other {
                let left = best.step.min(b.step);
                let right = best.step.max(b.step);
                let span = right - left;
                if !(left < proposal && proposal < right) || span >= 0.66 * older_width {
                    proposal = left + 0.5 * span;
                }
                if !(left < proposal && proposal < right) {
                    return Ok(());
                }
                older_width = previous_width;
                previous_width = span;
            } else {
                if step == maximum {
                    return Ok(());
                }
                let upper = maximum.min(step + 4.0 * width);
                proposal = if proposal.is_finite() {
                    upper.min((step + 0.1 * width).max(proposal))
                } else {
                    upper
                };
                if proposal <= step {
                    return Ok(());
                }
            }
            step = proposal;
        }
    }

    /// Restore opposite slopes by bisection when the value is high but the slope is negative.
    fn update(
        &mut self,
        mut a: Sample,
        mut b: Option<Sample>,
        mut trial: Sample,
    ) -> Result<Option<(Sample, Option<Sample>)>> {
        loop {
            if trial.slope >= 0.0 {
                return Ok(Some((a, Some(trial))));
            }
            if trial.value - self.start.value <= self.allowance.expect("approximate search") {
                if b.is_none_or(|right| right.slope >= 0.0) {
                    return Ok(Some((trial, b)));
                }
                a = trial;
            } else {
                b = Some(trial);
            }
            let end = b.expect("a high trial supplies the right endpoint").step;
            let midpoint = a.step + 0.5 * (end - a.step);
            if !(a.step < midpoint && midpoint < end) {
                return Ok(None);
            }
            let Some(sample) = self.probe(midpoint, (a.step, end), LineSearchPhase::Bisection)?
            else {
                return Ok(None);
            };
            trial = sample;
        }
    }

    /// Bracket opposite slopes, then apply Hager and Zhang's double secant update.
    fn hager_zhang(&mut self) -> Result<()> {
        let mut left = self.start;
        let maximum = self.domain.maximum_step;
        let mut step = self.controls.initial_step.min(maximum);
        let mut right = loop {
            let Some(trial) =
                self.probe(step, (left.step, maximum), LineSearchPhase::Bracketing)?
            else {
                return Ok(());
            };
            let Some((a, b)) = self.update(left, None, trial)? else {
                return Ok(());
            };
            left = a;
            if let Some(b) = b {
                break b;
            }
            if step == maximum {
                return Ok(());
            }
            step = maximum.min(5.0 * step);
        };
        loop {
            let old_width = right.step - left.step;
            let mut proposal = secant(left, right);
            for phase in [LineSearchPhase::Secant, LineSearchPhase::SecondSecant] {
                if !(left.step < proposal && proposal < right.step) {
                    break;
                }
                let Some(trial) = self.probe(proposal, (left.step, right.step), phase)? else {
                    return Ok(());
                };
                let Some((a, Some(b))) = self.update(left, Some(right), trial)? else {
                    return Ok(());
                };
                let (old_left, old_right) = (left, right);
                (left, right) = (a, b);
                // Extrapolate from the endpoint replaced by the first secant.
                if trial.step == left.step {
                    proposal = secant(old_left, left);
                } else if trial.step == right.step {
                    proposal = secant(old_right, right);
                } else {
                    break;
                }
            }
            if right.step - left.step > 0.66 * old_width {
                let midpoint = left.step + 0.5 * (right.step - left.step);
                if !(left.step < midpoint && midpoint < right.step) {
                    return Ok(());
                }
                let Some(trial) = self.probe(
                    midpoint,
                    (left.step, right.step),
                    LineSearchPhase::Bisection,
                )?
                else {
                    return Ok(());
                };
                let Some((a, Some(b))) = self.update(left, Some(right), trial)? else {
                    return Ok(());
                };
                (left, right) = (a, b);
            }
        }
    }
}

/// Zero of the line through two slopes. NaN requests a safeguard.
fn secant(a: Sample, b: Sample) -> f64 {
    let scale = a.slope.abs().max(b.slope.abs());
    let first = a.slope / scale;
    let difference = b.slope / scale - first;
    if difference == 0.0 {
        f64::NAN
    } else {
        a.step - (b.step - a.step) * (first / difference)
    }
}

/// Minimize the cubic that matches both values and slopes. NaN requests a safeguard.
fn cubic_minimum(a: Sample, b: Sample) -> f64 {
    let width = b.step - a.step;
    let mean = (b.value - a.value) / width;
    let scale = mean.abs().max(a.slope.abs()).max(b.slope.abs());
    if !scale.is_finite() || scale == 0.0 {
        return f64::NAN;
    }
    // For u = (step - a.step) / width, the derivative divided by scale is
    // A*u² + 2*B*u + C. Choose the root with positive curvature in step coordinates.
    let (first, last, mean) = (a.slope / scale, b.slope / scale, mean / scale);
    let quadratic = 3.0 * (first + last - 2.0 * mean);
    let linear = 3.0 * mean - 2.0 * first - last;
    let discriminant = linear * linear - quadratic * first;
    if discriminant <= 0.0 {
        return f64::NAN;
    }
    let root = discriminant.sqrt().copysign(width);
    let u = if (linear + root).abs() > (linear - root).abs() {
        -first / (linear + root)
    } else if quadratic != 0.0 {
        (root - linear) / quadratic
    } else {
        return f64::NAN;
    };
    a.step + width * u
}
