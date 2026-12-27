//! Stochastic global optimization (StoGO) by subdivision and local search.
//!
//! StoGO combines branch and bound with random starts (Madsen, Zertchaninov
//! and Žilinskas, 1998). This variant samples the supplied point in the root
//! box and the midpoint of each child. Independent uniform draws start
//! projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) searches
//! inside each box. The scalar merit must be finite and differentiable.
//!
//! Let `d[j]` be the distance from the sample to the farther face on axis j.
//! If `M[j]` bounds the absolute partial derivative throughout the box,
//! integrating along a segment from the sample gives the lower bound
//! `sample_value - sum(M * d)`. StoGO estimates M from the sample gradient
//! and the gradients at the starts of local steps. A steeper region can go
//! unseen. These heuristic bounds only rank boxes. They cannot justify
//! discarding a box or certify a global minimum.
//!
//! The lowest estimate wins, with ties going to the oldest box. StoGO
//! bisects its longest usable side and visits both children before ranking
//! again. Finite differences need room for a three-point stencil in each child.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::constrained::ConstraintResiduals;
use crate::differentiation::{DerivativeControls, calculate_gradient, validate_domain};
use crate::evaluation::CountedObjective;
use crate::results::retain_record;
use crate::workflow::{PointProblem, SolveResult, SolverDetails};
use crate::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, EvaluationBudget, EvaluationCounts, EvaluationLedger,
    Gradient, LimitedMemoryBfgsOptions, LocalRunRecord, ObservationWitness, OptimizationResult,
    OptimizationStatus, PointBounds, QualificationEvidence, limited_memory_bfgs, qualify_result,
};

/// Control box visits and projected local searches in [`stogo`].
#[derive(Clone, Debug)]
pub struct StogoOptions {
    /// Maximum boxes to visit. Zero evaluates only the supplied design. Default 31.
    pub max_iterations: usize,
    /// Cap on all objective rows, including local runs and derivative probes.
    /// The smaller of this and the problem budget applies. Default 100,000.
    pub max_evaluations: usize,
    /// Positive number of uniform local starts per box. Default 2.
    /// Tradeoff: fewer starts save work but can miss a basin.
    pub starts_per_box: usize,
    /// Positive step limit per local run. Default 40.
    /// Tradeoff: a shorter run saves work but can stop far from a minimum.
    pub local_max_iterations: usize,
    /// Finite nonnegative projected gradient tolerance of each local run. Default 1e-6.
    pub gradient_tolerance: f64,
    /// Positive finite relative step, scalar or one per coordinate.
    /// Defaults to [`DEFAULT_GRADIENT_STEP`].
    pub gradient_step: CoordinateControl,
    /// Seed of the ChaCha8 random stream. Default 0.
    pub seed: u64,
    /// Keep selected box visits. Local evidence remains available separately. Default true.
    pub retain_history: bool,
    /// Positive spacing of retained visits. Also keep the first and latest. Default 1.
    pub history_stride: usize,
    /// Positive cap on the most recent selected visits. Default None keeps them all.
    pub history_limit: Option<usize>,
}

impl Default for StogoOptions {
    fn default() -> Self {
        Self {
            max_iterations: 31,
            max_evaluations: 100_000,
            starts_per_box: 2,
            local_max_iterations: 40,
            gradient_tolerance: 1e-6,
            gradient_step: DEFAULT_GRADIENT_STEP.into(),
            seed: 0,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl StogoOptions {
    /// Check box, local search and history controls before sampling.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a value outside the domain stated on its field.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("starts_per_box", self.starts_per_box),
            ("local_max_iterations", self.local_max_iterations),
            ("history_stride", self.history_stride),
            ("history_limit", self.history_limit.unwrap_or(1)),
        ] {
            if value == 0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be positive"
                )));
            }
        }
        if !self.gradient_tolerance.is_finite() || self.gradient_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "gradient_tolerance must be finite and nonnegative".into(),
            ));
        }
        self.gradient_step.validate("gradient_step")
    }
}

/// Check the domain independently of the starting row supplied by a workflow phase.
pub(crate) fn validate_problem(
    problem: &PointProblem<'_, '_>,
    options: &StogoOptions,
) -> Result<()> {
    options.validate()?;
    if problem.constraints.is_some() {
        return Err(DesignOptError::InvalidInput(
            "stogo accepts only box constraints".into(),
        ));
    }
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "stogo cannot use integer variables".into(),
        ));
    }
    if problem
        .bounds
        .lengths()
        .iter()
        .any(|width| !width.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "stogo requires finite bounds and widths".into(),
        ));
    }
    options
        .gradient_step
        .expand(problem.bounds.dimension(), "gradient_step")?;
    Ok(())
}

/// One visited box and the best observation across all boxes so far.
#[derive(Clone, Debug, serde::Serialize)]
pub struct StogoIteration {
    /// One-based visit number.
    pub iteration: usize,
    /// Best observed design so far, including trial and probe points.
    pub point: Array1<f64>,
    /// Merit of that observation.
    pub objective_value: f64,
    /// Box used by the local runs of this visit.
    pub bounds: PointBounds,
    /// Visit that produced the parent box. None at the root.
    pub parent_iteration: Option<usize>,
    /// Zero-based axis cut to make this child. None at the root.
    pub split_dimension: Option<usize>,
    /// Reference design for the box estimate.
    pub sample: Array1<f64>,
    /// Merit at the sample.
    pub sample_value: f64,
    /// Gradient at the sample.
    pub sample_gradient: Array1<f64>,
    /// Largest sampled absolute derivative per coordinate used in the estimate.
    pub gradient_limits: Array1<f64>,
    /// Heuristic priority. None when the calculation overflowed.
    pub estimated_lower_bound: Option<f64>,
    /// Local starts in call order, one row per attempted run.
    pub starts: Array2<f64>,
    /// Zero-based indices of these runs in [`StogoResult::local_runs`].
    pub local_run_indices: Vec<usize>,
    /// Cumulative work through this visit.
    pub counts: EvaluationCounts,
    /// Wall time through this visit in seconds.
    pub elapsed_seconds: f64,
}

/// Return true to stop after a recorded box, including one with an interrupted local search.
pub type StogoProgressCallback<'a> = dyn FnMut(&StogoIteration) -> bool + 'a;

/// Best observed merit and the separate local evidence of a StoGO search.
///
/// `MaxIterations` counts boxes. `MaxEvaluations` counts objective rows and
/// takes precedence over simultaneous box limits and callback stops.
/// `NoRepresentableProgress` means no box admits another usable search.
/// `NumericalError` means the box estimate overflowed. Local convergence
/// applies only to the local problem, which can have new faces.
#[derive(Clone, Debug)]
pub struct StogoResult {
    /// Best observation, including local trials and derivative probes.
    /// The supplied point if the budget denied the initial row.
    pub point: Array1<f64>,
    /// Merit of that observation. None without an observation.
    pub objective_value: Option<f64>,
    /// Supplied design.
    pub initial_point: Array1<f64>,
    /// Initial merit. None without an observation.
    pub initial_objective_value: Option<f64>,
    /// No residuals for a box-only search.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Qualified stop status.
    pub status: OptimizationStatus,
    /// Termination before workflow selection.
    pub solver_status: OptimizationStatus,
    /// False because sampled slopes give no global certificate.
    pub success: bool,
    /// Whether a row or box limit stopped the search.
    pub budget_exhausted: bool,
    /// Box feasibility. None without an observation.
    pub feasible: Option<bool>,
    /// Largest bound excess. None without an observation.
    pub constraint_violation: Option<f64>,
    /// Reason for stopping.
    pub message: String,
    /// Visits with a complete sample gradient, including interrupted local runs.
    pub n_iterations: usize,
    /// Cumulative work. Each local run counts as one subproblem.
    pub counts: EvaluationCounts,
    /// Wall time in seconds.
    pub elapsed_seconds: f64,
    /// State before the first uniform draw. None if no local run started.
    pub initial_rng_state: Option<ChaCha8Rng>,
    /// Selected visits in order.
    pub history: Vec<StogoIteration>,
    /// All attempted local searches with their own status, costs and step histories.
    pub local_runs: Vec<LocalRunRecord>,
    /// Box of each local run in the same order, even when visit history is disabled.
    /// Interpret projected gradients relative to this box.
    pub local_bounds: Vec<PointBounds>,
}

/// Reverse priority so that the heap returns the lowest estimate and then the oldest visit.
struct Leaf {
    estimate: f64,
    iteration: usize,
    bounds: PointBounds,
}

impl Ord for Leaf {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .estimate
            .partial_cmp(&self.estimate)
            .expect("only finite estimates enter the heap")
            .then_with(|| other.iteration.cmp(&self.iteration))
    }
}

impl PartialOrd for Leaf {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Leaf {
    fn eq(&self, other: &Self) -> bool {
        self.iteration == other.iteration && self.estimate == other.estimate
    }
}

impl Eq for Leaf {}

/// Form each midpoint without adding two large endpoints.
fn midpoint(bounds: &PointBounds) -> Array1<f64> {
    Array1::from_shape_fn(bounds.dimension(), |j| {
        let (lo, hi) = (bounds.lower()[j], bounds.upper()[j]);
        (lo + (hi - lo) / 2.0).clamp(lo, hi)
    })
}

/// A one-sided stencil can take two steps of a quarter width on the longer side.
/// Keep one unit of rounding within the relative offset allowance of differentiation.
fn stencil_width(lo: f64, hi: f64) -> f64 {
    if lo == hi {
        return 0.0;
    }
    (4.0 / 1e-6) * (lo.next_up() - lo).max(hi - hi.next_down())
}

/// Bisect the longest side with room for two usable children. The first axis wins ties.
fn split(
    bounds: &PointBounds,
    differences: bool,
) -> Result<Option<(usize, PointBounds, PointBounds)>> {
    let mid = midpoint(bounds);
    let mut longest = 0.0;
    let mut axis = None;
    for (j, &m) in mid.iter().enumerate() {
        let (lo, hi) = (bounds.lower()[j], bounds.upper()[j]);
        if lo < m
            && m < hi
            && hi - lo > longest
            && (!differences || (m - lo).min(hi - m) >= stencil_width(lo, hi))
        {
            axis = Some(j);
            longest = hi - lo;
        }
    }
    let Some(j) = axis else { return Ok(None) };
    let mut left = bounds.upper().clone();
    let mut right = bounds.lower().clone();
    left[j] = mid[j];
    right[j] = mid[j];
    Ok(Some((
        j,
        PointBounds::new(bounds.lower().clone(), left)?,
        PointBounds::new(right, bounds.upper().clone())?,
    )))
}

/// Preserve the native search evidence alongside its workflow summary.
fn local_record(local: OptimizationResult) -> LocalRunRecord {
    let mut result = SolveResult::new(local.point.clone(), SolverDetails::Custom);
    result.initial_point = local.initial_point.clone();
    result.initial_objective_value = local.initial_objective_value;
    result.objective_value = local.objective_value;
    result.status = local.status;
    result.solver_status = local.solver_status;
    result.success = local.success;
    result.feasible = local.feasible;
    result.constraint_violation = local.constraint_violation;
    result.message = local.message.clone();
    result.n_iterations = local.n_iterations;
    result.counts = local.counts;
    result.elapsed_seconds = local.elapsed_seconds;
    result.details = SolverDetails::LimitedMemoryBfgs(Box::new(local));
    LocalRunRecord {
        start: result.initial_point.clone(),
        counts: result.counts,
        result,
    }
}

/// Minimize a smooth merit by splitting boxes and running random local searches.
///
/// Supply one finite continuous initial design inside a box with finite widths.
/// Only bound constraints apply. For several objective columns use
/// [`ObjectiveEvaluator::with_vector_objective`](crate::ObjectiveEvaluator::with_vector_objective)
/// and pass its scalar merit as the objective. A supplied `gradient` differentiates
/// this merit and may probe it inside the current box. Otherwise StoGO uses
/// bound-aware three-point differences. Each probe consumes one objective row.
/// `progress` receives every visit independently of history retention.
/// The returned [`StogoResult`] keeps the best observed merit and all local runs.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls or domains, `Evaluation` for
/// invalid callback outputs and `Numerical` for unusable finite differences.
/// Callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, stogo::{StogoOptions, stogo}, workflow::PointProblem};
/// use ndarray::{ArrayView1, array};
///
/// let mut f = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.25).powi(2));
/// let bounds = PointBounds::new(array![0.0], array![1.0])?;
/// let mut problem = PointProblem::new(&mut f, bounds, array![0.8].view());
/// let options = StogoOptions { max_iterations: 3, seed: 3, ..Default::default() };
/// let result = stogo(&mut problem, &options, None, None)?;
/// assert_eq!(result.history[1].sample, array![0.25]);
/// assert_eq!(result.point, array![0.25]);
/// assert!(!result.success);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn stogo(
    problem: &mut PointProblem<'_, '_>,
    options: &StogoOptions,
    mut gradient: Option<&mut dyn Gradient>,
    mut progress: Option<&mut StogoProgressCallback<'_>>,
) -> Result<StogoResult> {
    let started = Instant::now();
    validate_problem(problem, options)?;
    if problem.initial_design.nrows() != 1 {
        return Err(DesignOptError::InvalidInput(
            "stogo requires exactly one initial point".into(),
        ));
    }
    let initial_point = problem.initial_design.row(0).to_owned();
    validate_domain(initial_point.view(), Some(&problem.bounds))?;
    let limit = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let differences = gradient.is_none();
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    let mut initial_rng_state = None;
    let mut local_runs = Vec::new();
    let mut local_bounds = Vec::new();
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut gradient_count = 0;
    let mut analytic_count = gradient.as_ref().map(|_| 0);
    let counts = |gradient, analytic_gradient, subproblems| EvaluationCounts {
        gradient,
        analytic_gradient,
        subproblems,
        ..ledger.counts()
    };

    // Admit probes one at a time. A denied probe cannot erase an earlier improvement.
    let mut local_options = LimitedMemoryBfgsOptions {
        max_iterations: options.local_max_iterations,
        gradient_step: options.gradient_step.clone(),
        gradient_tolerance: options.gradient_tolerance,
        evaluation_batch_size: Some(1),
        ..Default::default()
    };
    let controls = DerivativeControls {
        evaluation_batch_size: local_options.evaluation_batch_size,
        ..DerivativeControls::nominal(&local_options.gradient_step, &local_options.typical_x)
    };
    let initial_objective_value = CountedObjective::with_ledger(problem.objective, ledger.clone())
        .evaluate(initial_point.view())?;
    let mut best_point = initial_point.clone();
    let mut best_value = initial_objective_value;
    let mut queue = BinaryHeap::<Leaf>::new();
    let mut pending = Vec::new();
    let widths = problem.bounds.lengths();
    if widths.iter().any(|&width| width > 0.0)
        && (!differences
            || widths.iter().enumerate().all(|(j, &width)| {
                width >= stencil_width(problem.bounds.lower()[j], problem.bounds.upper()[j])
            }))
    {
        pending.push((problem.bounds.clone(), None, None));
    }
    let status = loop {
        if ledger.remaining() == Some(0) {
            break OptimizationStatus::MaxEvaluations;
        }
        if n_iterations == options.max_iterations {
            break OptimizationStatus::MaxIterations;
        }
        // Visit both children before ranking this split against the other leaves.
        while pending.is_empty() {
            let Some(parent) = queue.pop() else { break };
            if let Some((axis, left, right)) = split(&parent.bounds, differences)? {
                pending.push((right, Some(parent.iteration), Some(axis)));
                pending.push((left, Some(parent.iteration), Some(axis)));
            }
        }
        let Some((bounds, parent_iteration, split_dimension)) = pending.pop() else {
            break OptimizationStatus::NoRepresentableProgress;
        };
        // A rejected trial or a derivative probe may be the best observation of the run.
        let mut observe = |point: ArrayView1<'_, f64>| {
            if !bounds.contains(point) {
                return Err(DesignOptError::InvalidInput(
                    "a gradient probe left the current stogo box".into(),
                ));
            }
            let value = problem.objective.evaluate(point)?;
            if !value.is_finite() {
                return Err(DesignOptError::Evaluation(
                    "stogo requires finite merits".into(),
                ));
            }
            if best_value.is_none_or(|best| value < best) {
                best_point.assign(&point);
                best_value = Some(value);
            }
            Ok(value)
        };
        let mut calls = CountedObjective::with_ledger(&mut observe, ledger.clone());
        let (sample, sample_value) = if parent_iteration.is_none() {
            (
                initial_point.clone(),
                initial_objective_value.expect("initial row admitted"),
            )
        } else {
            let center = midpoint(&bounds);
            let Some(value) = calls.evaluate(center.view())? else {
                break OptimizationStatus::MaxEvaluations;
            };
            (center, value)
        };
        let computed = calculate_gradient(
            &mut calls,
            &sample,
            sample_value,
            &bounds,
            &controls,
            local_options.gradient_stencil,
            &mut gradient,
        )?;
        gradient_count += calls.counts.gradient;
        if let Some(count) = &mut analytic_count {
            *count += calls.counts.analytic_gradient.unwrap_or(0);
        }
        let Some(computed) = computed else {
            break OptimizationStatus::MaxEvaluations;
        };
        let sample_gradient = computed.value;
        let mut gradient_limits = sample_gradient.mapv(f64::abs);
        let before = local_runs.len();
        let mut interrupted = false;
        for _ in 0..options.starts_per_box {
            local_options.max_evaluations = ledger.remaining();
            if local_options.max_evaluations == Some(0) {
                break;
            }
            initial_rng_state.get_or_insert_with(|| rng.clone());
            let start = Array1::from_shape_fn(bounds.dimension(), |j| {
                let (lo, hi) = (bounds.lower()[j], bounds.upper()[j]);
                (lo + rng.random::<f64>() * (hi - lo)).clamp(lo, hi)
            });
            let local = limited_memory_bfgs(
                &mut observe,
                start.view(),
                &bounds,
                &local_options,
                gradient
                    .as_mut()
                    .map(|callback| &mut **callback as &mut dyn Gradient),
                None,
            )?;
            // The local cap was the remaining capacity. Charge its physical calls once.
            ledger.charge(&local.counts);
            gradient_count += local.counts.gradient;
            if let Some(count) = &mut analytic_count {
                *count += local.counts.analytic_gradient.unwrap_or(0);
            }
            for step in &local.history {
                gradient_limits.zip_mut_with(&step.gradient, |m, g| *m = m.max(g.abs()));
            }
            interrupted = local.status == OptimizationStatus::MaxEvaluations;
            local_runs.push(local_record(local));
            local_bounds.push(bounds.clone());
            if interrupted {
                break;
            }
        }
        let distance = Array1::from_shape_fn(bounds.dimension(), |j| {
            (sample[j] - bounds.lower()[j]).max(bounds.upper()[j] - sample[j])
        });
        let estimate = sample_value - gradient_limits.dot(&distance);
        n_iterations += 1;
        let mut stopped = false;
        if options.retain_history || progress.is_some() {
            let starts =
                Array2::from_shape_fn((local_runs.len() - before, bounds.dimension()), |(i, j)| {
                    local_runs[before + i].start[j]
                });
            let record = StogoIteration {
                iteration: n_iterations,
                point: best_point.clone(),
                objective_value: best_value.expect("the sample was observed"),
                bounds: bounds.clone(),
                parent_iteration,
                split_dimension,
                sample,
                sample_value,
                sample_gradient,
                gradient_limits,
                estimated_lower_bound: estimate.is_finite().then_some(estimate),
                starts,
                local_run_indices: (before..local_runs.len()).collect(),
                counts: counts(gradient_count, analytic_count, local_runs.len()),
                elapsed_seconds: started.elapsed().as_secs_f64(),
            };
            stopped = progress.as_mut().is_some_and(|callback| callback(&record));
            if options.retain_history {
                retain_record(
                    &mut history,
                    record,
                    options.history_stride,
                    options.history_limit,
                    |r| r.iteration,
                );
            }
        }
        if interrupted || ledger.remaining() == Some(0) {
            break OptimizationStatus::MaxEvaluations;
        }
        if stopped {
            break OptimizationStatus::Stopped;
        }
        if !estimate.is_finite() {
            break OptimizationStatus::NumericalError;
        }
        queue.push(Leaf {
            estimate,
            iteration: n_iterations,
            bounds,
        });
    };

    let witness = best_value
        .map(|value| ObservationWitness::new(best_point.clone(), Some(value), true, Some(0.0)))
        .transpose()?;
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |row| {
            QualificationEvidence::Known(row.feasible)
        });
    let qualified = qualify_result(status, false, evidence, ledger.exhausted());
    let message = match qualified.status {
        OptimizationStatus::MaxIterations => "The search reached the box limit.",
        OptimizationStatus::MaxEvaluations => "The objective row budget ended the search.",
        OptimizationStatus::Stopped => "The callback stopped the search.",
        OptimizationStatus::NoRepresentableProgress => "No box has room for another search.",
        OptimizationStatus::NumericalError => "The box estimate exceeded the finite range.",
        _ => unreachable!("StoGO cannot certify a minimum"),
    };
    Ok(StogoResult {
        point: best_point,
        objective_value: best_value,
        initial_point,
        initial_objective_value,
        final_constraints: None,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        budget_exhausted: matches!(
            qualified.status,
            OptimizationStatus::MaxIterations | OptimizationStatus::MaxEvaluations
        ),
        feasible: qualified.feasible,
        constraint_violation: witness.and_then(|row| row.constraint_violation),
        message: message.into(),
        n_iterations,
        counts: counts(gradient_count, analytic_count, local_runs.len()),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        initial_rng_state,
        history: history.into(),
        local_runs,
        local_bounds,
    })
}
