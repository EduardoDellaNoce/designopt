//! Brent's bounded minimization with signed steps and independent interval evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{ArrayView1, Axis};

use super::{LineSearch, LineSearchPhase as Phase, LineTrials};
use crate::{
    LineSearchIteration, LineSearchResult, Objective, ObjectiveEvaluation, ObjectiveEvaluator,
    PointBounds,
};

/// Configure [`brent_search`] or pass these controls as a [`LineSearch`] for nonnegative steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrentOptions {
    /// Positive limit on interval reductions. Endpoint and selection calls are extra. Default `100`.
    pub max_iterations: usize,
    /// Positive finite absolute step tolerance. Default `1e-10`.
    /// The search adds the square root of machine precision times the best step magnitude.
    /// A larger tolerance can save calls but miss a small decrease.
    pub step_tolerance: f64,
    /// Keep the trial sequence. Default `true`. Turning this off saves memory.
    pub retain_history: bool,
}

impl Default for BrentOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            step_tolerance: 1e-10,
            retain_history: true,
        }
    }
}

impl BrentOptions {
    /// Validate the refinement controls before any callback.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a zero limit or a nonpositive or nonfinite tolerance.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            return Err(DesignOptError::InvalidInput(
                "max_iterations must be positive".into(),
            ));
        }
        if !self.step_tolerance.is_finite() || self.step_tolerance <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "step_tolerance must be finite and positive".into(),
            ));
        }
        Ok(())
    }
}

/// Report a bounded step and the interval that remains after Brent refinement.
#[derive(Clone, Debug, serde::Serialize)]
pub struct BrentSearchResult {
    /// Signed multiplier of the direction, or zero on rejection.
    pub step_size: f64,
    /// True only when the selected observation strictly improves on the start.
    pub converged: bool,
    /// True when both endpoints lie within twice the combined tolerance of the best step.
    /// A zero-length interval satisfies this test.
    pub interval_converged: bool,
    /// Final lower and upper step limits.
    pub final_interval: (f64, f64),
    /// Optional trial records in sample order.
    pub iterations: Vec<LineSearchIteration>,
    /// Confirmed improving observation, even without history.
    pub accepted_trial: Option<LineSearchIteration>,
    /// Merit decomposition of an accepted evaluator trial.
    pub accepted_evaluation: Option<ObjectiveEvaluation>,
    /// Last trial when the search rejects the selection.
    pub last_rejected_trial: Option<LineSearchIteration>,
    /// New objective observations, excluding a supplied starting value.
    pub n_evaluations: usize,
}

impl LineSearch for BrentOptions {
    fn search(
        &mut self,
        objective: &mut dyn LineTrials,
        point: ArrayView1<'_, f64>,
        direction: ArrayView1<'_, f64>,
        maximum_step: f64,
    ) -> Result<LineSearchResult> {
        let start = objective.starting_value();
        let bounds = objective.bounds().clone();
        let search = brent_search(
            objective,
            point,
            direction,
            maximum_step,
            0.0,
            Some(&bounds),
            self,
            Some(start),
        )?;
        Ok(LineSearchResult {
            step_size: search.step_size,
            converged: search.converged,
            n_trials: search.n_evaluations,
            iterations: search.iterations,
            n_gradient_evaluations: None,
            wolfe_options: None,
            acceptance_condition: None,
            accepted_trial: search.accepted_trial,
            last_rejected_trial: search.last_rejected_trial,
        })
    }
}

/// Minimize a scalar along a bounded line through `starting_point`.
///
/// The start and direction are finite vectors of equal length. The interval must contain zero.
/// Use `minimum_step = 0.0` for a forward search. Infinite limits require bounds that give
/// a finite width. A supplied `starting_value` saves one call. Values may be finite or `+inf`.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, line geometry or bounds.
/// Nonfinite trial designs and invalid values are errors. Callback errors pass through.
///
/// # Examples
///
/// ```
/// use designopt_point::line_search::{BrentOptions, brent_search};
/// use ndarray::{array, ArrayView1};
/// let mut f = |x: ArrayView1<'_, f64>| Ok((x[0] + 1.0).powi(2));
/// let result = brent_search(&mut f, array![0.].view(), array![1.].view(),
///     2., -2., None, &BrentOptions::default(), None)?;
/// assert!(result.interval_converged && (result.step_size + 1.).abs() < 1e-8);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn brent_search(
    objective: &mut dyn Objective,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    minimum_step: f64,
    bounds: Option<&PointBounds>,
    options: &BrentOptions,
    starting_value: Option<f64>,
) -> Result<BrentSearchResult> {
    Ok(refine(
        |point| objective.evaluate(point).map(Some),
        starting_point,
        direction,
        maximum_step,
        minimum_step,
        bounds,
        options,
        starting_value,
    )?
    .expect("unlimited scalar search"))
}

/// Minimize an evaluator merit and keep the accepted observation.
///
/// Inputs and outputs follow [`brent_search`]. Each new observation uses [`ObjectiveEvaluator::evaluate`].
///
/// # Errors
///
/// Returns the errors of [`brent_search`] and the evaluator.
#[allow(clippy::too_many_arguments)]
pub fn brent_search_with_evaluator(
    evaluator: &mut ObjectiveEvaluator<'_, '_>,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    minimum_step: f64,
    bounds: Option<&PointBounds>,
    options: &BrentOptions,
    starting_value: Option<f64>,
) -> Result<BrentSearchResult> {
    Ok(brent_observations(
        |point| Ok(evaluator.evaluate(point.insert_axis(Axis(0)))?.1.pop()),
        starting_point,
        direction,
        maximum_step,
        minimum_step,
        bounds,
        options,
        starting_value,
    )?
    .expect("unlimited evaluator search"))
}

/// An improving selection is always the last call. A denied callback interrupts the whole line.
#[allow(clippy::too_many_arguments)]
pub(crate) fn brent_observations(
    mut evaluate: impl FnMut(ArrayView1<'_, f64>) -> Result<Option<ObjectiveEvaluation>>,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    minimum_step: f64,
    bounds: Option<&PointBounds>,
    options: &BrentOptions,
    starting_value: Option<f64>,
) -> Result<Option<BrentSearchResult>> {
    let mut latest = None;
    let Some(mut search) = refine(
        |point| {
            latest = evaluate(point)?;
            Ok(latest.as_ref().map(|record| record.objective))
        },
        starting_point,
        direction,
        maximum_step,
        minimum_step,
        bounds,
        options,
        starting_value,
    )?
    else {
        return Ok(None);
    };
    if search.converged {
        search.accepted_evaluation = latest;
    }
    Ok(Some(search))
}

/// Keep both endpoints eligible while refining an interval around the best sampled step.
#[allow(clippy::too_many_arguments)]
fn refine(
    mut evaluate: impl FnMut(ArrayView1<'_, f64>) -> Result<Option<f64>>,
    start: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    minimum_step: f64,
    bounds: Option<&PointBounds>,
    options: &BrentOptions,
    starting_value: Option<f64>,
) -> Result<Option<BrentSearchResult>> {
    options.validate()?;
    if start.len() != direction.len()
        || start.iter().chain(direction.iter()).any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "starting_point and direction must be finite and have the same size".into(),
        ));
    }
    let (mut left, mut right) = (minimum_step, maximum_step);
    if !(left <= 0.0 && right >= 0.0) {
        return Err(DesignOptError::InvalidInput(
            "minimum_step <= 0 <= maximum_step is required.".into(),
        ));
    }
    if let Some(bounds) = bounds {
        left = left.max(-bounds.maximum_step(start, (-&direction).view())?);
        right = right.min(bounds.maximum_step(start, direction)?);
    }
    if direction.iter().all(|&d| d == 0.0) {
        (left, right) = (0.0, 0.0);
    }
    if !(right - left).is_finite() {
        return Err(DesignOptError::InvalidInput(
            "minimum_step and maximum_step must give a finite interval width".into(),
        ));
    }

    let mut iterations = Vec::new();
    let mut n_evaluations = 0;
    let mut sample =
        |step: f64, phase, working_interval| -> Result<Option<(LineSearchIteration, f64)>> {
            let mut point = &start + &(&direction * step);
            if let Some(bounds) = bounds {
                point = bounds.clip(point.view())?;
            }
            if point.iter().any(|x| !x.is_finite()) {
                return Err(DesignOptError::Numerical(
                    "A trial design is not finite.".into(),
                ));
            }
            let value = match starting_value {
                Some(value) if step == 0.0 => value,
                _ => {
                    let Some(value) = evaluate(point.view())? else {
                        return Ok(None);
                    };
                    n_evaluations += 1;
                    value
                }
            };
            if value.is_nan() || value == f64::NEG_INFINITY {
                return Err(DesignOptError::Evaluation(
                    "The objective must be finite or positive infinity.".into(),
                ));
            }
            let trial = LineSearchIteration {
                iteration: n_evaluations,
                phase,
                step_size: step,
                point,
                objective_value: Some(value),
                directional_derivative: None,
                working_interval,
            };
            if options.retain_history {
                iterations.push(trial.clone());
            }
            Ok(Some((trial, value)))
        };

    let phase = if left == right {
        Phase::ZeroLength
    } else {
        Phase::Start
    };
    let Some((mut last, initial)) = sample(0.0, phase, (left, right))? else {
        return Ok(None);
    };
    // x is the best step. w and v supply the other two points of the parabola.
    let (mut x, mut w, mut v) = (0.0, 0.0, 0.0);
    let (mut fx, mut fw, mut fv) = (initial, initial, initial);
    for step in [left, right] {
        if step == 0.0 {
            continue;
        }
        let Some((trial, value)) = sample(step, Phase::Endpoint, (left, right))? else {
            return Ok(None);
        };
        last = trial;
        if value < fx {
            (v, fv, w, fw, x, fx) = (w, fw, x, fx, step, value);
        } else if w == x || value < fw {
            (v, fv, w, fw) = (w, fw, step, value);
        } else {
            (v, fv) = (step, value);
        }
    }

    let (mut movement, mut previous) = (0.0_f64, 0.0_f64);
    let mut interval_converged = false;
    for iteration in 0..=options.max_iterations {
        let tolerance = options.step_tolerance + f64::EPSILON.sqrt() * x.abs();
        interval_converged = 0.5 * (x - left).max(right - x) <= tolerance;
        if interval_converged || iteration == options.max_iterations {
            break;
        }

        let midpoint = left + 0.5 * (right - left);
        let side = if x < midpoint { right - x } else { left - x };
        let mut phase = Phase::GoldenSection;
        // Scale both coordinates of the fit to avoid products of large step and merit differences.
        let scale = fx.abs().max(fw.abs()).max(fv.abs());
        if previous.abs() > tolerance
            && scale > 0.0
            && scale.is_finite()
            && x != w
            && x != v
            && w != v
        {
            let width = (x - w).abs().max((x - v).abs());
            let (a, b) = ((x - w) / width, (x - v) / width);
            let q = b * (fx / scale - fw / scale);
            let r = a * (fx / scale - fv / scale);
            if q != r {
                let offset = 0.5 * (a * r - b * q) / (q - r) * width;
                if offset.abs() < previous.abs() / 2.0 && left < x + offset && x + offset < right {
                    phase = Phase::QuadraticInterpolation;
                    (previous, movement) = (movement, offset);
                    if (x + offset - left).min(right - (x + offset)) < 2.0 * tolerance {
                        movement = tolerance.copysign(side);
                    }
                }
            }
        }
        if phase == Phase::GoldenSection {
            previous = side;
            movement = (3.0 - 5.0_f64.sqrt()) / 2.0 * side;
        }
        let step = x + movement.abs().max(tolerance).copysign(movement);
        let Some((trial, value)) = sample(step, phase, (left, right))? else {
            return Ok(None);
        };
        last = trial;
        if value < fx {
            if step < x {
                right = x;
            } else {
                left = x;
            }
            (v, fv, w, fw, x, fx) = (w, fw, x, fx, step, value);
        } else {
            if step < x {
                left = step;
            } else {
                right = step;
            }
            if value <= fw || w == x {
                (v, fv, w, fw) = (w, fw, step, value);
            } else if value <= fv || v == x || v == w {
                (v, fv) = (step, value);
            }
        }
    }

    if fx < initial && last.step_size != x {
        let Some(selected) = sample(x, Phase::Selection, (left, right))? else {
            return Ok(None);
        };
        (last, fx) = selected;
    }
    let converged = fx < initial;
    let (accepted_trial, last_rejected_trial) = if converged {
        (Some(last), None)
    } else {
        (None, Some(last))
    };
    Ok(Some(BrentSearchResult {
        step_size: if converged { x } else { 0.0 },
        converged,
        interval_converged,
        final_interval: (left, right),
        iterations,
        accepted_trial,
        accepted_evaluation: None,
        last_rejected_trial,
        n_evaluations,
    }))
}
