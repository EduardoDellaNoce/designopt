//! Unconstrained optimization by quadratic approximation (UOBYQA).
//!
//! Powell's method fits a complete quadratic through (n + 1)(n + 2)/2 observations
//! in n variables. Two displacements per axis determine slopes and diagonal curvature.
//! One displacement per pair of axes determines mixed curvature. The fit is unique
//! while no nonzero quadratic vanishes at all sample points.
//!
//! The trust region is a ball about the best observation. A Moré-Sorensen step
//! minimizes the model in this ball. Agreement between the predicted and observed
//! decreases controls the trust radius. The current resolution limits how far
//! this radius can shrink.
//!
//! Each sample has a Lagrange polynomial equal to one there and zero at all other
//! samples. Its magnitude at a trial measures how strongly that sample affects the
//! prediction. Replacement favors large magnitudes and distant samples, since
//! Taylor errors can grow cubically with distance. After short or unsuccessful steps,
//! a geometry step brings a distant sample closer. It maximizes the absolute Lagrange
//! polynomial over the resolution ball to keep the new fit well determined. This
//! implementation refreshes distant samples before reducing the resolution,
//! without estimating a bound on third derivatives.
//!
//! The objective should be smooth and deterministic, with no bounds or constraints.
//! All coordinates share one radius, so their scales should be comparable.
//! Noise can dominate the fit at small radii. Reaching the final resolution measures
//! local progress and does not prove stationarity. Updating all Lagrange polynomials
//! costs O(n^4) per iteration, so UOBYQA suits small n. Initial and periodic dense
//! factorizations cost O(n^6).
//!
//! See M. J. D. Powell (2002), *UOBYQA: unconstrained optimization by quadratic
//! approximation*, Mathematical Programming 92, 555-582.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2};

use crate::interpolation::InterpolationResult;
use crate::interpolation_models::InterpolationSet;
use crate::quadratic_interpolation::{next_radius, observe};
use crate::results::retain_record;
use crate::trust_region::more_sorensen_step;
use crate::workflow::PointProblem;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, ObjectiveEvaluation,
    ObservationWitness, OptimizationStatus, QualificationEvidence, qualify_result,
};

/// Controls for [`uobyqa`].
#[derive(Clone, Debug)]
pub struct UobyqaOptions {
    /// Positive finite starting resolution and trust radius in design units. Default `1.0`.
    pub initial_radius: f64,
    /// Last resolution in `(0, initial_radius]`. Default `1e-6`.
    /// Tradeoff: a larger radius can save evaluations but miss nearby improvements.
    pub final_radius: f64,
    /// Maximum iterations after initialization. Zero evaluates only the start. Default `1000`.
    pub max_iterations: usize,
    /// Positive objective row limit including initialization. Default `10_000`.
    pub max_evaluations: usize,
    /// Keep interpolation data and model derivatives. Default `false`.
    /// Tradeoff: storage per retained iteration grows cubically with dimension.
    pub retain_model: bool,
    /// Keep iteration records independently of the progress callback. Default `true`.
    pub retain_history: bool,
    /// Positive record spacing. The first and latest iterations also qualify. Default `1`.
    pub history_stride: usize,
    /// Positive limit on recent selected records. Default `None` keeps all selected records.
    pub history_limit: Option<usize>,
    /// Merit policy. The default compares raw objective values.
    pub evaluation: EvaluationOptions,
}

impl Default for UobyqaOptions {
    /// Use the defaults stated on the fields.
    fn default() -> Self {
        Self {
            initial_radius: 1.0,
            final_radius: 1e-6,
            max_iterations: 1000,
            max_evaluations: 10_000,
            retain_model: false,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            evaluation: EvaluationOptions::default(),
        }
    }
}

impl UobyqaOptions {
    /// Validate the radii, limits and merit policy before evaluation.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if !self.initial_radius.is_finite() || self.initial_radius <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "initial_radius must be finite and positive.".into(),
            ));
        }
        if !(self.final_radius > 0.0 && self.final_radius <= self.initial_radius) {
            return Err(DesignOptError::InvalidInput(
                "final_radius must lie in (0, initial_radius].".into(),
            ));
        }
        if self.max_evaluations == 0 || self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "max_evaluations, history_stride and a supplied history_limit must be positive."
                    .into(),
            ));
        }
        self.evaluation.validate()
    }
}

/// One UOBYQA decision and the best observation after it.
#[derive(Clone, Debug, serde::Serialize)]
pub struct UobyqaIteration {
    /// One-based iteration number before history thinning.
    pub iteration: usize,
    /// Best observed design after this decision.
    pub point: Array1<f64>,
    /// Merit of `point`.
    pub objective_value: f64,
    /// Resolution before the decision, in design units.
    pub radius: f64,
    /// Trust radius before the decision, in design units.
    pub trust_radius: f64,
    /// `trust-region` tests a model minimum. `geometry` moves a distant sample.
    /// `reduce-radius` refines the resolution. `converged` marks the final resolution test.
    pub step_kind: &'static str,
    /// Trial design, or None without a new observation.
    pub trial_point: Option<Array1<f64>>,
    /// Merit of the trial design, or None without a new observation.
    pub trial_objective_value: Option<f64>,
    /// Observed decrease divided by predicted decrease for a trust-region trial only.
    pub reduction_ratio: Option<f64>,
    /// Zero-based sample row removed, or None without a replacement.
    pub replaced_index: Option<usize>,
    /// Squared Lagrange value of the removed row at the trial, or None without replacement.
    pub denominator: Option<f64>,
    /// Best design before the decision.
    pub model_center: Array1<f64>,
    /// Sample rows before the decision, when `retain_model` is true.
    pub interpolation_points: Option<Array2<f64>>,
    /// Sample merits in row order before the decision, when `retain_model` is true.
    pub interpolation_values: Option<Array1<f64>>,
    /// Model gradient at `model_center`, when `retain_model` is true.
    pub model_gradient: Option<Array1<f64>>,
    /// Model Hessian at `model_center`, when `retain_model` is true.
    pub model_hessian: Option<Array2<f64>>,
    /// Cumulative callback and subproblem counts.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// Observe each completed decision. Returning true stops before the convergence test.
pub type UobyqaProgressCallback<'a> = dyn FnMut(&UobyqaIteration) -> bool + 'a;

/// Best observation, including partial initialization.
///
/// `Converged` requires a short or unsuccessful step at the final resolution with all
/// samples within twice that radius. A distinct short final trial gets one last evaluation.
/// `counts.subproblems` counts completed trust-region and geometry searches.
/// Model derivatives require no gradient or Hessian calls.
pub type UobyqaResult = InterpolationResult<UobyqaIteration>;

/// Validate the domain before a workflow chooses the starting design.
pub(crate) fn validate_problem(
    problem: &PointProblem<'_, '_>,
    options: &UobyqaOptions,
) -> Result<()> {
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "uobyqa requires continuous variables.".into(),
        ));
    }
    if problem.constraints.is_some() {
        return Err(DesignOptError::InvalidInput(
            "uobyqa does not support constraints.".into(),
        ));
    }
    if problem
        .bounds
        .lower()
        .iter()
        .chain(problem.bounds.upper())
        .any(|x| x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "uobyqa requires unbounded coordinates with no finite bounds.".into(),
        ));
    }
    if problem.initial_design.ncols() != problem.bounds.dimension() {
        return Err(DesignOptError::InvalidInput(
            "initial_design must match the number of variables.".into(),
        ));
    }
    Ok(())
}

fn trust_radius(radius: f64, trust: f64, length: f64, ratio: f64) -> f64 {
    let next = if ratio <= 0.1 {
        0.5 * length
    } else if ratio <= 0.7 {
        (0.5 * trust).max(length)
    } else {
        trust.max(1.25 * length).max(radius + length)
    };
    if next <= 1.5 * radius { radius } else { next }
}

/// Minimize a smooth unconstrained objective with a complete quadratic model.
///
/// Supply one finite continuous start and unbounded coordinates. The smaller of the
/// problem budget and `max_evaluations` limits objective rows. The progress callback
/// receives each completed decision even when the result retains no history.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, constraints or starting design.
/// Callback and merit policy errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, workflow::PointProblem};
/// use designopt_point::uobyqa::{uobyqa, UobyqaOptions};
/// use ndarray::{array, ArrayView1};
///
/// let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] + x[1]).powi(2) + (x[1] - 1.0).powi(2));
/// let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(2)?, array![0., 0.].view());
/// let result = uobyqa(&mut problem, &UobyqaOptions::default(), None)?;
/// assert!(result.success && (result.point[0] + 1.0).abs() < 1e-6);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn uobyqa(
    problem: &mut PointProblem<'_, '_>,
    options: &UobyqaOptions,
    mut progress: Option<&mut UobyqaProgressCallback<'_>>,
) -> Result<UobyqaResult> {
    use OptimizationStatus::{
        Converged, MaxEvaluations, MaxIterations, NoRepresentableProgress, NumericalError, Stopped,
    };
    let start = Instant::now();
    validate_problem(problem, options)?;
    if problem.initial_design.nrows() != 1
        || !problem.bounds.contains(problem.initial_design.row(0))
    {
        return Err(DesignOptError::InvalidInput(
            "uobyqa requires exactly one finite initial design.".into(),
        ));
    }
    let initial = problem.initial_design.row(0).to_owned();
    let n = initial.len();
    let limit = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut subproblems = 0;
    let mut best = observe(problem, &initial, &options.evaluation, &ledger)?;
    let initial_objective_value = best.as_ref().map(|row| row.objective);
    let mut radius = options.initial_radius;
    let mut trust = radius;

    // Retain every improvement, even if the next sample or model update fails.
    let mut evaluate =
        |point: &Array1<f64>, incumbent: &mut ObjectiveEvaluation| -> Result<Option<f64>> {
            if !point.iter().all(|x| x.is_finite()) {
                return Ok(None);
            }
            let Some(row) = observe(problem, point, &options.evaluation, &ledger)? else {
                return Ok(None);
            };
            let value = row.objective;
            if value < incumbent.objective {
                *incumbent = row;
            }
            Ok(value.is_finite().then_some(value))
        };
    let unavailable = || {
        if ledger.exhausted() {
            (
                MaxEvaluations,
                "The evaluation budget denied an objective row.",
            )
        } else {
            (
                NumericalError,
                "Interpolation requires finite points and merits.",
            )
        }
    };

    let (status, message) = 'solve: {
        let Some(best) = best.as_mut() else {
            break 'solve unavailable();
        };
        let first_value = best.objective;
        if !first_value.is_finite() {
            break 'solve unavailable();
        }
        if options.max_iterations == 0 {
            break 'solve (MaxIterations, "Reached max_iterations.");
        }

        // Two samples per axis fix the slopes and diagonal curvatures.
        let mut rows = vec![initial.clone()];
        let mut merits = vec![first_value];
        let mut preferred = initial.clone();
        for i in 0..n {
            let mut first = initial.clone();
            first[i] += radius;
            if first[i] == initial[i] {
                break 'solve (
                    NoRepresentableProgress,
                    "An initial displacement rounded to zero.",
                );
            }
            let Some(first_merit) = evaluate(&first, best)? else {
                break 'solve unavailable();
            };
            // Continue downhill or probe the opposite side.
            let downhill = first_merit < first_value;
            let mut second = initial.clone();
            second[i] += if downhill { 2.0 * radius } else { -radius };
            if second[i] == initial[i] || second[i] == first[i] {
                break 'solve (
                    NoRepresentableProgress,
                    "An initial displacement duplicated a sample.",
                );
            }
            let Some(second_merit) = evaluate(&second, best)? else {
                break 'solve unavailable();
            };
            preferred[i] = if downhill || first_merit <= second_merit {
                first[i]
            } else {
                second[i]
            };
            rows.extend([first, second]);
            merits.extend([first_merit, second_merit]);
        }
        // Each mixed curvature needs one additional observation.
        for i in 0..n {
            for j in i + 1..n {
                let mut point = initial.clone();
                point[i] = preferred[i];
                point[j] = preferred[j];
                let Some(value) = evaluate(&point, best)? else {
                    break 'solve unavailable();
                };
                rows.push(point);
                merits.push(value);
            }
        }
        let points = Array2::from_shape_fn((rows.len(), n), |(i, j)| rows[i][j]);
        let mut values = Array1::from(merits);
        let Some(mut samples) = InterpolationSet::new(&points, &best.point) else {
            break 'solve (NumericalError, "The initial interpolation set lost rank.");
        };

        let mut check_geometry = false;
        for iteration in 1..=options.max_iterations {
            let Some(model) = samples.fit(&values, None) else {
                break 'solve (NumericalError, "The quadratic fit failed.");
            };
            let center = &model.origin;
            let center_value = best.objective;
            let (old_radius, old_trust) = (radius, trust);
            let mut distances = Vec::new();
            let mut farthest = 0;
            for (i, row) in samples.points().rows().into_iter().enumerate() {
                let distance = (&row - center).iter().copied().fold(0.0, f64::hypot);
                if !distance.is_finite() {
                    break 'solve (NumericalError, "A sample distance overflowed.");
                }
                distances.push(distance);
                if distance > distances[farthest] {
                    farthest = i;
                }
            }

            let mut step = Array1::zeros(n);
            let mut length = 0.0;
            if !check_geometry {
                let Some(solution) = more_sorensen_step(&model.hessian, &model.gradient, trust)
                else {
                    break 'solve (NumericalError, "The trust-region subproblem failed.");
                };
                subproblems += 1;
                step = solution;
                // Rounding at the boundary must not make a failed trial repeat forever.
                length = step.iter().copied().fold(0.0, f64::hypot).min(trust);
                check_geometry = length < 0.5 * radius;
            }

            let mut index = None;
            let mut ratio = None;
            let mut denominator = None;
            let mut predicted = None;
            let (kind, trial) = if check_geometry {
                check_geometry = false;
                if distances[farthest] > 2.0 * radius {
                    let Some(point) = samples.geometry_point(farthest, radius) else {
                        break 'solve (NumericalError, "The geometry subproblem failed.");
                    };
                    subproblems += 1;
                    if samples.points().rows().into_iter().any(|row| row == point) {
                        break 'solve (
                            NoRepresentableProgress,
                            "A geometry step duplicated a sample.",
                        );
                    }
                    index = Some(farthest);
                    ("geometry", Some(point))
                } else if radius > options.final_radius {
                    (radius, trust) = next_radius(radius, options.final_radius);
                    ("reduce-radius", None)
                } else {
                    let point = center + &step;
                    ("converged", (point != *center).then_some(point))
                }
            } else {
                let point = center + &step;
                if point == *center {
                    break 'solve (
                        NoRepresentableProgress,
                        "The trust-region trial rounded to the center.",
                    );
                }
                predicted = model.change(&(&point - center)).map(|change| -change);
                if !predicted.is_some_and(|p| p > 0.0) {
                    break 'solve (NumericalError, "The model failed to predict a decrease.");
                }
                ("trust-region", Some(point))
            };

            let mut trial_value = None;
            let mut replacement = None;
            if let Some(point) = trial.as_ref() {
                let Some(value) = evaluate(point, best)? else {
                    break 'solve unavailable();
                };
                trial_value = Some(value);
                if let Some(decrease) = predicted {
                    let agreement = (center_value - value) / decrease;
                    if !agreement.is_finite() {
                        break 'solve (NumericalError, "The reduction ratio is nonfinite.");
                    }
                    ratio = Some(agreement);
                    trust = trust_radius(radius, trust, length, agreement);
                    if !trust.is_finite() {
                        break 'solve (NumericalError, "The trust radius overflowed.");
                    }

                    // A nonimproving trial must improve geometry and preserve the best sample.
                    let Some(lagrange) = samples.lagrange_values(point) else {
                        break 'solve (NumericalError, "The Lagrange values overflowed.");
                    };
                    let improved = value < center_value;
                    let mut largest = if improved { -1.0 } else { 1.0 };
                    for (i, &distance) in distances.iter().enumerate() {
                        let score = (distance / radius).max(1.0).powi(3) * lagrange[i].abs();
                        if !score.is_finite() {
                            break 'solve (NumericalError, "The replacement score overflowed.");
                        }
                        if score > largest && (improved || distance > 0.0) {
                            largest = score;
                            index = Some(i);
                        }
                    }
                    check_geometry = !improved
                        && length <= radius
                        && index.is_none_or(|i| distances[i] <= 2.0 * radius);
                }
                if let Some(i) = index {
                    denominator = samples.denominators(point).map(|d| d[i]);
                    if !denominator.is_some_and(|d| d > 0.0) {
                        break 'solve (
                            NumericalError,
                            "The Lagrange replacement denominator is unavailable.",
                        );
                    }
                    let Some(updated) = samples.replace(i, point, Some(&best.point)) else {
                        break 'solve (NumericalError, "The interpolation set lost rank.");
                    };
                    replacement = Some((i, updated, value));
                }
            }

            n_iterations = iteration;
            if options.retain_history || progress.is_some() {
                let record = UobyqaIteration {
                    iteration,
                    point: best.point.clone(),
                    objective_value: best.objective,
                    radius: old_radius,
                    trust_radius: old_trust,
                    step_kind: kind,
                    trial_point: trial,
                    trial_objective_value: trial_value,
                    reduction_ratio: ratio,
                    replaced_index: index,
                    denominator,
                    model_center: model.origin,
                    interpolation_points: options.retain_model.then(|| samples.points().clone()),
                    interpolation_values: options.retain_model.then(|| values.clone()),
                    model_gradient: options.retain_model.then_some(model.gradient),
                    model_hessian: options.retain_model.then_some(model.hessian),
                    counts: EvaluationCounts {
                        subproblems,
                        ..ledger.counts()
                    },
                    elapsed_seconds: start.elapsed().as_secs_f64(),
                };
                let stop = progress.as_mut().is_some_and(|callback| callback(&record));
                if options.retain_history {
                    retain_record(
                        &mut history,
                        record,
                        options.history_stride,
                        options.history_limit,
                        |r| r.iteration,
                    );
                }
                if stop {
                    break 'solve (Stopped, "Stopped by callback.");
                }
            }
            if kind == "converged" {
                break 'solve (
                    Converged,
                    "The interpolation set is local at the final radius.",
                );
            }
            if let Some((i, updated, value)) = replacement {
                samples = updated;
                values[i] = value;
            }
        }
        (MaxIterations, "Reached max_iterations.")
    };

    let witness = best
        .map(|row| {
            let feasible = problem.bounds.contains(row.point.view());
            ObservationWitness::new(row.point, Some(row.objective), feasible, Some(0.0))
        })
        .transpose()?;
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |row| {
            QualificationEvidence::Known(row.feasible)
        });
    let qualified = qualify_result(status, status == Converged, evidence, ledger.exhausted());
    Ok(UobyqaResult {
        objective_value: witness.as_ref().and_then(|row| row.objective_value),
        constraint_violation: witness.as_ref().and_then(|row| row.constraint_violation),
        point: witness.map_or_else(|| initial.clone(), |row| row.point),
        initial_point: initial,
        initial_objective_value,
        final_constraints: None,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message: message.into(),
        n_iterations,
        counts: EvaluationCounts {
            subproblems,
            ..ledger.counts()
        },
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: history.into(),
    })
}
