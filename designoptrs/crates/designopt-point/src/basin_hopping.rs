//! Basin hopping by Monte Carlo minimization.
//!
//! A basin consists of starts that lead a local solver to the same minimum.
//! Li and Scheraga (1987) combined local minimization with Metropolis sampling.
//! Wales and Doye (1997) viewed the resulting landscape as stairs. The height of
//! each stair is the minimum reached in that basin. A hop between wells depends
//! on their difference in height, even across a high barrier.
//!
//! After the first local solve, each hop adds an independent uniform displacement
//! to each coordinate of the current endpoint. The method clips the trial to the
//! bounds, minimizes again and scores the endpoint under the outer merit policy.
//! With feasible-first selection a smaller constraint excess wins and a larger
//! one loses. For equal excess or scalar-merit selection, the Metropolis test
//! accepts a nonincrease. An increase d passes with probability `exp(-d / T)`
//! at positive temperature T. A high acceptance rate increases the step size
//! to explore farther. A low rate decreases it.
//!
//! The staircase assumes repeatable observations and reliable local solves.
//! A truncated local solve can still supply an endpoint. Its status and
//! stationarity evidence apply only to that solve. The best observed endpoint
//! can differ from the current one and gives no certificate of global optimality.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::constrained::{ConstraintResiduals, NonfiniteModelPolicy};
use crate::evaluation::objective_channel;
use crate::local_run::{LocalRunRecord, run_local, validate_local_solver};
use crate::merit::merit_record;
use crate::population::{ConstraintSelection, merit_term_names, physical_violation};
use crate::results::retain_record;
use crate::workflow::{PointProblem, PointSolver};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, EvaluationReservation,
    ObjectiveEvaluation, ObservationWitness, OptimizationStatus, QualificationEvidence,
    qualify_result,
};

/// Controls for [`basin_hopping`].
#[derive(Clone, Debug)]
pub struct BasinHoppingOptions {
    /// Local solver with its own options. Default [`PointSolver::LimitedMemoryBfgs`].
    pub local_solver: Box<PointSolver>,
    /// Maximum hops after the initial local solve. Default 100.
    pub max_iterations: usize,
    /// Combined objective and constraint row cap. Zero admits no calls. Default 100000.
    /// Each local solve leaves room for one complete outer observation.
    pub max_evaluations: usize,
    /// Positive finite initial half-width of each uniform displacement. Default 0.5.
    pub step_size: f64,
    /// Finite nonnegative temperature in merit units. Zero rejects increases. Default 1.
    pub temperature: f64,
    /// Target fraction accepted per interval, strictly between 0 and 1. Default 0.5.
    pub target_acceptance_rate: f64,
    /// Positive number of hops per adjustment. Default 10.
    pub adaptation_interval: usize,
    /// Step multiplier strictly between 0 and 1. Default 0.9.
    /// Below target, multiply by this factor. Above target, divide by it.
    pub step_factor: f64,
    /// Compare tolerance-adjusted constraint excess first or use merit alone.
    /// Default [`ConstraintSelection::FeasibleFirst`].
    pub constraint_selection: ConstraintSelection,
    /// Outer merit policy for the scalar objective. Default no constraint terms.
    /// Constraint terms require [`ConstraintSelection::ScalarMerit`].
    pub evaluation: EvaluationOptions,
    /// Seed of the ChaCha8 stream for displacements and acceptance draws. Default 0.
    pub seed: u64,
    /// Keep merit decompositions in the hop records. Default false.
    /// This also runs penalty policies with a zero penalty constant.
    pub retain_evaluations: bool,
    /// Keep hop records. Default true. Local runs are always retained.
    pub retain_history: bool,
    /// Positive spacing of retained hops. The first and latest also qualify. Default 1.
    pub history_stride: usize,
    /// Positive cap on the latest retained records. Default `None` keeps all selected records.
    pub history_limit: Option<usize>,
}

impl Default for BasinHoppingOptions {
    fn default() -> Self {
        Self {
            local_solver: Box::new(PointSolver::LimitedMemoryBfgs(Default::default())),
            max_iterations: 100,
            max_evaluations: 100_000,
            step_size: 0.5,
            temperature: 1.0,
            target_acceptance_rate: 0.5,
            adaptation_interval: 10,
            step_factor: 0.9,
            constraint_selection: ConstraintSelection::FeasibleFirst,
            evaluation: EvaluationOptions::default(),
            seed: 0,
            retain_evaluations: false,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl BasinHoppingOptions {
    /// Check the solver, merit policy and hop settings before any draw or evaluation.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or an ineligible local solver.
    pub fn validate(&self) -> Result<()> {
        validate_local_solver(&self.local_solver)?;
        if !self.step_size.is_finite() || self.step_size <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "step_size must be finite and positive".into(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "temperature must be finite and nonnegative".into(),
            ));
        }
        for (name, value) in [
            ("target_acceptance_rate", self.target_acceptance_rate),
            ("step_factor", self.step_factor),
        ] {
            if !(0.0 < value && value < 1.0) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be strictly between 0 and 1"
                )));
            }
        }
        if self.adaptation_interval == 0
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput(
                "adaptation_interval, history_stride and a supplied history_limit must be positive"
                    .into(),
            ));
        }
        self.evaluation.validate()?;
        if self.evaluation.scalarizer.is_some() {
            return Err(DesignOptError::InvalidInput(
                "basin_hopping takes a scalar objective, remove the scalarizer".into(),
            ));
        }
        if self.constraint_selection == ConstraintSelection::FeasibleFirst
            && !merit_term_names(&self.evaluation).is_empty()
        {
            return Err(DesignOptError::InvalidInput(
                "constraint terms require constraint_selection scalar-merit".into(),
            ));
        }
        Ok(())
    }
}

/// One hop and the current endpoint after the Metropolis test.
#[derive(Clone, Debug, serde::Serialize)]
pub struct BasinHoppingIteration {
    /// One-based hop number before thinning. Also the trial index in `local_runs`.
    pub iteration: usize,
    /// Current endpoint, unchanged after rejection.
    pub point: Array1<f64>,
    /// Outer merit of the current endpoint.
    pub objective_value: f64,
    /// Current outer merit decomposition if requested.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Outer merit of the local trial endpoint. Positive infinity marks an unavailable score.
    pub trial_objective_value: f64,
    /// Probability of accepting the trial, in [0, 1].
    pub acceptance_probability: f64,
    /// True if the trial became the current endpoint.
    pub accepted: bool,
    /// Half-width used for this hop.
    pub step_size: f64,
    /// Fraction accepted since the previous adjustment, including this hop.
    pub acceptance_rate: f64,
    /// Index of the best finite endpoint so far, or `None` without one.
    pub best_run_index: Option<usize>,
    /// Cumulative work, including all local solves.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds from the start of the search.
    pub elapsed_seconds: f64,
}

/// Called after each completed hop, independently of history retention. True requests a stop.
pub type BasinHoppingProgressCallback<'a> = dyn FnMut(&BasinHoppingIteration) -> bool + 'a;

/// Best observed basin and the evidence from each local solve.
///
/// An infinite or out-of-bounds initial local endpoint gives `NoFiniteCandidate`.
/// Later such endpoints count as rejected hops. Local convergence never sets outer success.
#[derive(Clone, Debug)]
pub struct BasinHoppingResult {
    /// Best observed endpoint, or the projected start without a local endpoint.
    pub point: Array1<f64>,
    /// Outer merit at the returned design. None without a complete outer observation.
    pub objective_value: Option<f64>,
    /// First local endpoint. With room for only one observation, the projected start alone.
    pub initial_point: Array1<f64>,
    /// Outer merit at the initial point. None without a complete observation.
    pub initial_objective_value: Option<f64>,
    /// Residuals from the returned outer observation. None without constraints or observation.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Qualified stop status.
    pub status: OptimizationStatus,
    /// Solver stop status before workflow selection.
    pub solver_status: OptimizationStatus,
    /// False because the search has no global certificate.
    pub success: bool,
    /// Feasibility of the returned design. None without an outer observation.
    pub feasible: Option<bool>,
    /// Largest raw excess. None when feasibility is unavailable.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Completed hops before history thinning.
    pub n_iterations: usize,
    /// Work of the search. Each local run counts as one subproblem in addition to its own.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds for the whole call.
    pub elapsed_seconds: f64,
    /// Outer random stream before its first draw.
    pub initial_rng_state: ChaCha8Rng,
    /// Selected hops in order.
    pub history: Vec<BasinHoppingIteration>,
    /// Initial solve followed by each attempted hop, incomplete solves included.
    pub local_runs: Vec<LocalRunRecord>,
    /// Earliest run with the best finite outer score. None without such a run.
    pub best_run_index: Option<usize>,
}

impl BasinHoppingResult {
    /// Return the best local run with its own evidence, or `None` without a finite score.
    pub fn best_run(&self) -> Option<&LocalRunRecord> {
        self.best_run_index
            .and_then(|index| self.local_runs.get(index))
    }
}

/// One complete observation under the outer evaluation policy.
#[derive(Clone)]
struct Endpoint {
    evaluation: ObjectiveEvaluation,
    excess: f64,
    run_index: Option<usize>,
}

impl Endpoint {
    /// Score the endpoint independently of the local solver's own merit and residuals.
    fn observe(
        problem: &mut PointProblem<'_, '_>,
        point: ArrayView1<'_, f64>,
        run_index: Option<usize>,
        options: &BasinHoppingOptions,
        mut reservation: EvaluationReservation,
    ) -> Result<Self> {
        let points = point.insert_axis(Axis(0));
        let base = objective_channel(problem.objective, points, &mut reservation)?;
        let rejection_allowed = problem.objective.allows_positive_infinity()
            || problem
                .constraints
                .as_ref()
                .is_some_and(|source| source.nonfinite_policy == NonfiniteModelPolicy::Reject);
        if !(base[0].is_finite() || rejection_allowed && base[0] == f64::INFINITY) {
            return Err(DesignOptError::Evaluation(
                "objective returned non-finite values".into(),
            ));
        }
        let mut excess = 0.0;
        let residuals = if let Some(source) = problem.constraints.as_deref_mut() {
            let residuals = source.evaluate_channel(points, &mut reservation)?.remove(0);
            if options.constraint_selection == ConstraintSelection::FeasibleFirst {
                excess = physical_violation(&residuals, &source.tolerances);
            }
            Some(residuals)
        } else {
            None
        };
        let evaluation = merit_record(
            point,
            base.view(),
            residuals.as_ref(),
            &options.evaluation,
            options.retain_evaluations,
        )?;
        Ok(Self {
            run_index: run_index.filter(|_| evaluation.objective.is_finite()),
            evaluation,
            excess,
        })
    }

    /// Compare excesses before the Metropolis test on finite merits.
    fn acceptance_probability(&self, trial: &Self, temperature: f64) -> f64 {
        let current = self.evaluation.objective;
        let proposed = trial.evaluation.objective;
        if !proposed.is_finite() {
            return 0.0;
        }
        if !current.is_finite() || trial.excess < self.excess {
            return 1.0;
        }
        if trial.excess > self.excess {
            return 0.0;
        }
        if proposed <= current {
            return 1.0;
        }
        if temperature == 0.0 {
            return 0.0;
        }
        let increase = proposed - current;
        if increase.is_finite() {
            (-increase / temperature).exp()
        } else {
            // Opposite signs can overflow the difference while its ratio still fits.
            (current / temperature - proposed / temperature).exp()
        }
    }
}

/// Search across basins by perturbing and locally minimizing one design at a time.
///
/// Supply one finite continuous start. Bounds and constraints must meet the local
/// solver requirements. The smaller of the problem and option row limits applies.
/// The result retains every local run even when the progress callback stops the search.
///
/// # Errors
///
/// Returns `InvalidInput` for incompatible controls or problems. Callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, OptimizationStatus};
/// use designopt_point::basin_hopping::{BasinHoppingOptions, basin_hopping};
/// use designopt_point::workflow::PointProblem;
/// use ndarray::{ArrayView1, array};
///
/// let mut wells = |x: ArrayView1<'_, f64>| Ok((x[0] * x[0] - 1.0).powi(2));
/// let bounds = PointBounds::new(array![-2.0], array![2.0])?;
/// let mut problem = PointProblem::new(&mut wells, bounds, array![-0.8].view());
/// let options = BasinHoppingOptions { max_iterations: 3, step_size: 2.0, ..Default::default() };
/// let result = basin_hopping(&mut problem, &options, None)?;
/// assert_eq!(result.status, OptimizationStatus::MaxIterations);
/// assert_eq!(result.local_runs.len(), 4);
/// assert!(result.objective_value.unwrap() < 1e-10);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn basin_hopping(
    problem: &mut PointProblem<'_, '_>,
    options: &BasinHoppingOptions,
    mut progress: Option<&mut BasinHoppingProgressCallback<'_>>,
) -> Result<BasinHoppingResult> {
    let started = Instant::now();
    options.validate()?;
    if !problem.integer_variables.is_empty()
        || problem.initial_design.nrows() != 1
        || problem.initial_design.iter().any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "basin_hopping requires one finite continuous initial design".into(),
        ));
    }
    let mut initial_point = problem.bounds.clip(problem.initial_design.row(0))?;
    let mut initial_objective_value = None;
    let limit = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let constraint_rows = usize::from(problem.constraints.is_some());
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    let initial_rng_state = rng.clone();
    let mut runs = Vec::new();
    let mut history = VecDeque::new();
    let mut work = EvaluationCounts::default();
    let counts = |work: &EvaluationCounts| EvaluationCounts {
        gradient: work.gradient,
        hessian: work.hessian,
        hessian_vector_products: work.hessian_vector_products,
        subproblems: work.subproblems,
        ..ledger.counts()
    };
    let mut n_iterations = 0;
    let mut accepted_count = 0;
    let mut step = options.step_size;
    let mut best: Option<Endpoint> = None;
    let mut current: Option<Endpoint> = None;
    let mut status = OptimizationStatus::MaxIterations;
    let mut message = "Maximum number of hops reached.";

    for iteration in 0..=options.max_iterations {
        // Holding this reservation leaves a smaller budget for the local solve.
        let Ok(reservation) = ledger.reserve(1, constraint_rows) else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        if ledger
            .remaining()
            .is_some_and(|rows| rows < 1 + constraint_rows)
        {
            if iteration == 0 {
                let start =
                    Endpoint::observe(problem, initial_point.view(), None, options, reservation)?;
                initial_objective_value = Some(start.evaluation.objective);
                best = Some(start);
            }
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let start = if let Some(center) = &current {
            let moved = center.evaluation.point.mapv(|x| {
                let displacement = step * (2.0 * rng.random::<f64>() - 1.0);
                (x + displacement).clamp(f64::MIN, f64::MAX)
            });
            problem.bounds.clip(moved.view())?
        } else {
            initial_point.clone()
        };
        let run = run_local(problem, start.view(), &options.local_solver, &ledger)?;
        work.gradient += run.counts.gradient;
        work.hessian += run.counts.hessian;
        work.hessian_vector_products += run.counts.hessian_vector_products;
        work.subproblems += 1 + run.counts.subproblems;
        runs.push(run);
        let local = &runs[iteration].result;
        let Some(value) = local.objective_value else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        let trial = if value.is_finite() && problem.bounds.contains(local.point.view()) {
            Some(Endpoint::observe(
                problem,
                local.point.view(),
                Some(iteration),
                options,
                reservation,
            )?)
        } else {
            None
        };

        // The initial solve sets the current basin without a Metropolis test.
        let Some(center) = current.as_mut() else {
            let Some(first) = trial else {
                status = OptimizationStatus::NoFiniteCandidate;
                message = "No usable initial local endpoint.";
                break;
            };
            initial_point = first.evaluation.point.clone();
            initial_objective_value = Some(first.evaluation.objective);
            best = Some(first.clone());
            current = Some(first);
            continue;
        };
        let trial_value = trial
            .as_ref()
            .map_or(f64::INFINITY, |t| t.evaluation.objective);
        let probability = trial.as_ref().map_or(0.0, |t| {
            center.acceptance_probability(t, options.temperature)
        });
        let accepted = rng.random::<f64>() < probability;
        if accepted && let Some(candidate) = trial {
            if best.as_ref().is_none_or(|b| {
                !b.evaluation.objective.is_finite()
                    || (candidate.excess, trial_value) < (b.excess, b.evaluation.objective)
            }) {
                best = Some(candidate.clone());
            }
            *center = candidate;
            accepted_count += 1;
        }
        n_iterations = iteration;
        let block_size = (iteration - 1) % options.adaptation_interval + 1;
        let rate = accepted_count as f64 / block_size as f64;
        if options.retain_history || progress.is_some() {
            let record = BasinHoppingIteration {
                iteration,
                point: center.evaluation.point.clone(),
                objective_value: center.evaluation.objective,
                evaluation: options
                    .retain_evaluations
                    .then(|| center.evaluation.clone()),
                trial_objective_value: trial_value,
                acceptance_probability: probability,
                accepted,
                step_size: step,
                acceptance_rate: rate,
                best_run_index: best.as_ref().and_then(|b| b.run_index),
                counts: counts(&work),
                elapsed_seconds: started.elapsed().as_secs_f64(),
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
                status = OptimizationStatus::Stopped;
                message = "The callback stopped basin hopping.";
                break;
            }
        }
        if block_size == options.adaptation_interval {
            if rate > options.target_acceptance_rate {
                step = (step / options.step_factor).min(f64::MAX);
            } else if rate < options.target_acceptance_rate {
                step = (step * options.step_factor).max(f64::from_bits(1));
            }
            accepted_count = 0;
        }
    }

    if status == OptimizationStatus::MaxEvaluations {
        message = "The row budget stopped basin hopping.";
    }
    let best_run_index = best.as_ref().and_then(|b| b.run_index);
    let (witness, final_constraints) = if let Some(endpoint) = best {
        let row = endpoint.evaluation;
        let feasible = match (&row.constraints, &problem.constraints) {
            (Some(residuals), Some(source)) => residuals.feasible(&source.tolerances)?,
            (None, None) => true,
            _ => {
                return Err(DesignOptError::Numerical(
                    "Missing accepted constraint witness".into(),
                ));
            }
        };
        let violation = row
            .constraints
            .as_ref()
            .map_or(0.0, ConstraintResiduals::violation);
        let witness =
            ObservationWitness::new(row.point, Some(row.objective), feasible, Some(violation))?;
        (Some(witness), row.constraints)
    } else {
        (None, None)
    };
    // A rejected initial local endpoint leaves no outer design to qualify.
    let qualified = witness.as_ref().map(|row| {
        qualify_result(
            status,
            false,
            QualificationEvidence::Known(row.feasible),
            ledger.exhausted(),
        )
    });
    Ok(BasinHoppingResult {
        objective_value: witness.as_ref().and_then(|row| row.objective_value),
        constraint_violation: witness.as_ref().and_then(|row| row.constraint_violation),
        point: witness.map_or_else(|| initial_point.clone(), |row| row.point),
        initial_point,
        initial_objective_value,
        final_constraints,
        status: qualified.map_or(status, |q| q.status),
        solver_status: status,
        success: false,
        feasible: qualified.and_then(|q| q.feasible),
        message: message.into(),
        n_iterations,
        counts: counts(&work),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        initial_rng_state,
        history: history.into(),
        local_runs: runs,
        best_run_index,
    })
}
