//! One-start bounded acquisition search with an optional constraint: [`native_internal_acquisition_optimizer`].

use crate::AcquisitionOptimizerOptions;
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::RngCore;

/// Scalar function of designs, one value per row: an acquisition gain or a constraint residual.
///
/// A closure with the signature of [`SamplingScalarFunction::evaluate`] implements this trait.
pub trait SamplingScalarFunction {
    /// Return one value per finite design row. A gain must be finite; a constraint residual can be a signed
    /// infinity but not NaN.
    ///
    /// # Errors
    ///
    /// The error that stops the search.
    fn evaluate(&mut self, designs: ArrayView2<'_, f64>) -> Result<Array1<f64>>;
}

impl<F> SamplingScalarFunction for F
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    /// Call the closure with the designs.
    fn evaluate(&mut self, designs: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        self(designs)
    }
}

/// One local search problem: maximize `acquisition` from `start` inside `bounds`, optionally subject to
/// `constraint <= 0`.
pub struct SamplingAcquisitionProblem<'a> {
    /// Design box. Every query row stays inside it.
    pub bounds: &'a DesignBox,
    /// Start design, finite and inside the box.
    pub start: ArrayView1<'a, f64>,
    /// Gain to maximize.
    pub acquisition: &'a mut dyn SamplingScalarFunction,
    /// Constraint residual. A design is feasible when its residual is at or below zero (a closed region).
    /// `None` gives an unconstrained problem.
    pub constraint: Option<&'a mut dyn SamplingScalarFunction>,
    /// Search options.
    pub options: &'a AcquisitionOptimizerOptions,
}

/// State of the search after one iteration.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SamplingOptimizationIteration {
    /// Iteration number; `0` is the start.
    pub iteration: usize,
    /// Incumbent design.
    pub design: Array1<f64>,
    /// Gain of the incumbent.
    pub acquisition: f64,
    /// Constraint residual of the incumbent. `None` for an unconstrained problem.
    pub constraint_residual: Option<f64>,
    /// Step after the iteration, as a fraction of each box side length.
    pub relative_step: f64,
}

/// Result of one local acquisition search, from the built-in optimizer or a custom one.
///
/// `None` means that the optimizer did not report a value; it never means convergence or zero work.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SamplingOptimizationTrial {
    /// Final design, finite and inside the box.
    pub design: Array1<f64>,
    /// Negative gain of `design`: the optimizers minimize it.
    pub objective: f64,
    /// Whether the search converged. The built-in search reports `Some(true)` only at the step tolerance, or with
    /// no free coordinate, at a feasible design; it reports `Some(false)` after the iteration limit.
    pub converged: Option<bool>,
    /// Why the search stopped, in snake case. The built-in searches report `"step_tolerance"`,
    /// `"iteration_limit"`, `"fixed_domain"` (no free coordinate), `"not_refined"` (see
    /// [`AcquisitionOptimizerOptions::refined_starts`]), and the constrained forms `"step_tolerance_infeasible"`
    /// and `"fixed_domain_infeasible"`.
    pub termination: Option<String>,
    /// Query rows sent to the gain and constraint functions; each function counts its own rows.
    pub reported_query_rows: Option<usize>,
    /// Search iterations.
    pub iterations: Option<usize>,
    /// Status codes that a custom optimizer reports. Their meaning belongs to the optimizer. Empty for the built-in
    /// search.
    pub status_codes: Vec<i32>,
    /// One record per iteration, starting with the start. `None` unless
    /// [`AcquisitionOptimizerOptions::retain_history`] is set.
    pub history: Option<Vec<SamplingOptimizationIteration>>,
}

impl SamplingOptimizationTrial {
    /// Create a result that holds only a design and its objective. Every reported value is `None` or empty.
    pub fn coordinates(design: Array1<f64>, objective: f64) -> Self {
        Self {
            design,
            objective,
            converged: None,
            termination: None,
            reported_query_rows: None,
            iterations: None,
            status_codes: Vec::new(),
            history: None,
        }
    }
}

/// Optimizer of one [`SamplingAcquisitionProblem`]. It receives the gain and the constraint as separate functions.
///
/// A closure with the signature of [`SamplingAcquisitionOptimizer::optimize`] implements this trait.
pub trait SamplingAcquisitionOptimizer {
    /// Return one finite design inside the box, with the negative gain as `objective`. Report `None` for a value
    /// that the optimizer does not know.
    ///
    /// # Errors
    ///
    /// The error that stops the sampler.
    fn optimize(
        &mut self,
        problem: &mut SamplingAcquisitionProblem<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<SamplingOptimizationTrial>;
}

impl<F> SamplingAcquisitionOptimizer for F
where
    F: FnMut(
        &mut SamplingAcquisitionProblem<'_>,
        &mut dyn RngCore,
    ) -> Result<SamplingOptimizationTrial>,
{
    /// Call the closure with the problem and the random stream.
    fn optimize(
        &mut self,
        problem: &mut SamplingAcquisitionProblem<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<SamplingOptimizationTrial> {
        self(problem, rng)
    }
}

/// Maximize the gain from one start by a bounded coordinate pattern search, with an optional constraint.
///
/// This is the default [`SamplingAcquisitionOptimizer`]. Each iteration polls two rows per free coordinate, one
/// step down and one step up (a fraction of the box side length), clamped to the box, as in
/// [`optimize_acquisition`](crate::optimize_acquisition). The search moves to the best poll row that improves, and
/// halves the step otherwise. It stops when the step is at or below `step_tolerance`, or after
/// `maximum_iterations`. A poll row that the clamp puts back onto the incumbent is not evaluated, because it cannot
/// improve; this rule needs gain and constraint functions whose row values do not depend on the other rows, the
/// batch size, or the call order.
///
/// The constraint is never folded into a penalty. While the incumbent is infeasible (residual above zero), a row
/// improves when its residual (clipped at zero) is smaller, or equal with a larger gain. A feasible incumbent
/// accepts only feasible rows with a larger gain. A search that ends infeasible reports `converged: Some(false)`.
/// A step at the tolerance is a local search completion, not a proof of a global maximum. The search draws no
/// random number.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if the start is not finite or outside the box, a box side length is not
/// finite, `initial_step` is outside `(0, 1]`, `step_tolerance` is not finite and positive, or
/// `refined_starts = Some(0)`. [`DesignOptError::Numerical`] if a gain is not finite, a residual is NaN, or a
/// function returns the wrong count. Errors of the functions are returned unchanged.
pub fn native_internal_acquisition_optimizer(
    problem: &mut SamplingAcquisitionProblem<'_>,
    _rng: &mut dyn RngCore,
) -> Result<SamplingOptimizationTrial> {
    validate_problem(problem)?;
    let lengths = problem.bounds.lengths();
    let free: Vec<usize> = (0..lengths.len()).filter(|&j| lengths[j] > 0.0).collect();
    let mut point = problem.start.to_owned();
    let mut work_rows = 0;
    let (gain, residual) = evaluate_problem(
        problem,
        point.view().insert_axis(ndarray::Axis(0)),
        &mut work_rows,
    )?;
    let mut gain = gain[0];
    let mut residual = residual.map(|values| values[0]);
    let mut step = problem.options.initial_step;
    let mut iterations = 0;
    let mut history = problem.options.retain_history.then(|| {
        vec![SamplingOptimizationIteration {
            iteration: 0,
            design: point.clone(),
            acquisition: gain,
            constraint_residual: residual,
            relative_step: step,
        }]
    });
    let mut termination = if free.is_empty() {
        "fixed_domain"
    } else {
        "iteration_limit"
    };
    let mut converged = free.is_empty();
    if !free.is_empty() {
        for iteration in 0..problem.options.maximum_iterations {
            iterations += 1;
            let mut candidates =
                Array2::from_shape_fn((2 * free.len(), point.len()), |(_, j)| point[j]);
            for (axis, &j) in free.iter().enumerate() {
                for (side, sign) in [-1.0, 1.0].into_iter().enumerate() {
                    let unit = ((point[j] - problem.bounds.lower()[j]) / lengths[j] + sign * step)
                        .clamp(0.0, 1.0);
                    candidates[[2 * axis + side, j]] = if unit == 0.0 {
                        problem.bounds.lower()[j]
                    } else if unit == 1.0 {
                        problem.bounds.upper()[j]
                    } else {
                        (1.0 - unit) * problem.bounds.lower()[j] + unit * problem.bounds.upper()[j]
                    };
                }
            }
            // A poll row clamped back onto the incumbent repeats the incumbent gain and residual, so it
            // cannot improve. Skip it. A poll without other rows halves the step.
            let candidates = crate::acquisition::without_incumbent(candidates, point.view());
            let mut best = None;
            let mut best_gain = gain;
            let mut best_residual = residual;
            if candidates.nrows() != 0 {
                let (proposed_gain, proposed_residual) =
                    evaluate_problem(problem, candidates.view(), &mut work_rows)?;
                for i in 0..candidates.nrows() {
                    let candidate_residual = proposed_residual.as_ref().map(|values| values[i]);
                    if improves(
                        proposed_gain[i],
                        candidate_residual,
                        best_gain,
                        best_residual,
                    ) {
                        best = Some(i);
                        best_gain = proposed_gain[i];
                        best_residual = candidate_residual;
                    }
                }
            }
            if let Some(best) = best {
                point.assign(&candidates.row(best));
                gain = best_gain;
                residual = best_residual;
            } else {
                step *= 0.5;
            }
            if let Some(history) = &mut history {
                history.push(SamplingOptimizationIteration {
                    iteration: iteration + 1,
                    design: point.clone(),
                    acquisition: gain,
                    constraint_residual: residual,
                    relative_step: step,
                });
            }
            if step <= problem.options.step_tolerance {
                termination = "step_tolerance";
                converged = true;
                break;
            }
        }
    }
    if residual.is_some_and(|value| value > 0.0) {
        converged = false;
        if termination == "step_tolerance" {
            termination = "step_tolerance_infeasible";
        } else if termination == "fixed_domain" {
            termination = "fixed_domain_infeasible";
        }
    }
    Ok(SamplingOptimizationTrial {
        design: point,
        objective: -gain,
        converged: Some(converged),
        termination: Some(termination.into()),
        reported_query_rows: Some(work_rows),
        iterations: Some(iterations),
        status_codes: Vec::new(),
        history,
    })
}

/// Validate the problem before any gain or constraint call.
fn validate_problem(problem: &SamplingAcquisitionProblem<'_>) -> Result<()> {
    if problem.start.len() != problem.bounds.dimension()
        || !problem.start.iter().all(|v| v.is_finite())
        || !problem
            .bounds
            .contains(problem.start.insert_axis(ndarray::Axis(0)))?[0]
    {
        return Err(DesignOptError::InvalidInput(
            "optimizer start must be a finite in-box vector".into(),
        ));
    }
    if !problem.options.initial_step.is_finite()
        || problem.options.initial_step <= 0.0
        || problem.options.initial_step > 1.0
        || !problem.options.step_tolerance.is_finite()
        || problem.options.step_tolerance <= 0.0
        || !problem.bounds.lengths().iter().all(|v| v.is_finite())
    {
        return Err(DesignOptError::InvalidInput("native optimizer needs representable box lengths, relative step in (0,1], and positive finite tolerance".into()));
    }
    // One start is always refined; only a zero start count is invalid.
    problem.options.validate_refined_starts()
}

/// Evaluate one checked poll batch. Count the query rows of the gain and of the constraint separately.
fn evaluate_problem(
    problem: &mut SamplingAcquisitionProblem<'_>,
    points: ArrayView2<'_, f64>,
    work_rows: &mut usize,
) -> Result<(Array1<f64>, Option<Array1<f64>>)> {
    if !points.iter().all(|value| value.is_finite())
        || !problem
            .bounds
            .contains(points)?
            .iter()
            .all(|inside| *inside)
    {
        return Err(DesignOptError::Numerical(
            "native optimizer generated an invalid bounded query".into(),
        ));
    }
    *work_rows += points.nrows();
    let gains = problem.acquisition.evaluate(points)?;
    if gains.len() != points.nrows() || !gains.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "acquisition must return one finite gain per optimizer query".into(),
        ));
    }
    let constraint = if let Some(constraint) = &mut problem.constraint {
        *work_rows += points.nrows();
        let values = constraint.evaluate(points)?;
        if values.len() != points.nrows() || values.iter().any(|v| v.is_nan()) {
            return Err(DesignOptError::Numerical(
                "constraint must return one non-NaN residual per optimizer query".into(),
            ));
        }
        Some(values)
    } else {
        None
    };
    Ok((gains, constraint))
}

/// Compare the constraint residuals first, then the gains, so no penalty can trade feasibility for gain.
fn improves(
    gain: f64,
    residual: Option<f64>,
    previous_gain: f64,
    previous_residual: Option<f64>,
) -> bool {
    match (residual, previous_residual) {
        (Some(candidate), Some(previous)) if previous > 0.0 => {
            candidate.max(0.0) < previous || (candidate == previous && gain > previous_gain)
        }
        (Some(candidate), Some(_)) => candidate <= 0.0 && gain > previous_gain,
        _ => gain > previous_gain,
    }
}
