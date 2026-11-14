//! Native bounded acquisition optimization with optional predicted-region constraints.
//!
//! Coordinate pattern search compares finite acquisition gains. Infeasible starts first reduce positive constraint residuals.
//! A small search step establishes local search completion, not a global acquisition optimum.

use crate::AcquisitionOptimizerOptions;
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::RngCore;

/// Mutable sample-major scalar function used for acquisition gains or constraint residuals.
pub trait SamplingScalarFunction {
    /// Return one scalar per finite design row. Gains must be finite; constraint residuals may be signed infinity but not NaN.
    fn evaluate(&mut self, designs: ArrayView2<'_, f64>) -> Result<Array1<f64>>;
}

impl<F> SamplingScalarFunction for F
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    fn evaluate(&mut self, designs: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        self(designs)
    }
}

/// One bounded local optimization problem. Nonpositive constraint residuals define the closed feasible region.
pub struct SamplingAcquisitionProblem<'a> {
    pub bounds: &'a DesignBox,
    pub start: ArrayView1<'a, f64>,
    pub acquisition: &'a mut dyn SamplingScalarFunction,
    pub constraint: Option<&'a mut dyn SamplingScalarFunction>,
    pub options: &'a AcquisitionOptimizerOptions,
}

/// One accepted local-search state. Constraint residual is absent for an unconstrained problem.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SamplingOptimizationIteration {
    pub iteration: usize,
    pub design: Array1<f64>,
    pub acquisition: f64,
    pub constraint_residual: Option<f64>,
    pub relative_step: f64,
}

/// Useful optimizer output and optional reported convergence evidence. Objective is negative acquisition.
/// Missing callback evidence stays unavailable. It is never converted into successful convergence or zero work.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SamplingOptimizationTrial {
    pub design: Array1<f64>,
    pub objective: f64,
    pub converged: Option<bool>,
    pub termination: Option<String>,
    pub reported_query_rows: Option<usize>,
    pub iterations: Option<usize>,
    pub status_codes: Vec<i32>,
    pub history: Option<Vec<SamplingOptimizationIteration>>,
}

impl SamplingOptimizationTrial {
    /// Construct a coordinate/objective-only result. Validate coordinates against the problem box when accepting the trial.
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

/// Mutable optimizer collaborator. It receives real gain and constraint callbacks, not a penalty with hidden weights.
pub trait SamplingAcquisitionOptimizer {
    /// Return one finite in-box design and negative acquisition objective, preserving unknown optional work and convergence evidence.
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
    fn optimize(
        &mut self,
        problem: &mut SamplingAcquisitionProblem<'_>,
        rng: &mut dyn RngCore,
    ) -> Result<SamplingOptimizationTrial> {
        self(problem, rng)
    }
}

/// Maximize acquisition by bounded coordinate pattern search. Honor an optional closed scalar constraint.
/// Infeasible states prefer smaller positive residual, then larger gain. Feasible states accept only feasible gain improvements.
/// Halve the relative step when no candidate improves. Retain bounded iteration-limited candidates with explicit nonconvergence.
/// A poll row that the box clamp puts back onto the incumbent is not evaluated, because it cannot improve.
/// `reported_query_rows` counts only evaluated rows. This rule needs deterministic gain and constraint callbacks
/// whose row values do not depend on the other rows, the batch size, or the call order.
/// The default uses the existing native search controls. It does not reproduce SciPy SLSQP or its trajectories.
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

/// Validate all configured native controls before invoking acquisition or constraint callbacks.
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

/// Evaluate one checked candidate batch. Count actual callback query rows; scalar gain and residual calls remain distinct work.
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

/// Compare constraints lexicographically before gains. No hidden penalty can trade feasibility for acquisition.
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
