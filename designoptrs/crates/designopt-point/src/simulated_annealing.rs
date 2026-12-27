//! Simulated annealing in a finite box with optional local search.
//!
//! The search keeps its best observation separately from its current design.
//! A finite improvement or tie always moves the chain. An uphill move can
//! escape a local minimum. For an increase `d` at temperature `T`, the Metropolis
//! probability is `exp(-d/T)`. The Tsallis probability with acceptance index
//! `a` is `(1 + (a - 1) d/T)^(-1/(a - 1))` for a positive base, otherwise zero.
//! The limit at `a = 1` gives Metropolis. Infinite merit never passes.
//!
//! The visiting law proposes steps in fractions of the free bound widths.
//! Let `r` be the temperature divided by the initial temperature. Before step
//! scaling, the Gaussian law has variance `r/2`. The multivariate Cauchy law
//! has scale `r` and makes more long jumps. Both belong to the family of
//! Tsallis and Stariolo (1996). In `D` dimensions the density for index `q`
//! is proportional to
//!
//! `(1 + (q - 1) ||step||² / r^(2/(3 - q)))^(-1/(q - 1) - (D - 1)/2)`.
//!
//! This is a scaled multivariate Student distribution. A single random
//! denominator couples all components. Repeated reflection keeps even long
//! jumps in the box. Each block holds the temperature fixed. Geometric cooling
//! multiplies it by a constant. For block `k` starting at one, Tsallis cooling
//! sets `r = (2^(q - 1) - 1) / ((k + 1)^(q - 1) - 1)`. The limit at `q = 1`
//! gives logarithmic cooling and Gaussian visits, the classical method.
//! At `q = 2` inverse-time cooling and Cauchy visits give fast annealing.
//! Reannealing restarts cooling at the best design.
//!
//! Constraints enter the search through the scalar merit. The best observation
//! keeps its own residuals. A local solver can use a different merit, so its
//! endpoint receives a fresh outer evaluation. Neither a finite schedule nor
//! local convergence proves global optimality.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::f64::consts::{LN_2, SQRT_2, TAU};
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::constrained::{ConstraintResiduals, NonfiniteModelPolicy};
use crate::evaluation::objective_channel;
use crate::local_run::{LocalRunRecord, run_local, validate_local_solver};
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::workflow::{PointProblem, PointSolver};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, EvaluationReservation,
    ObjectiveEvaluation, ObservationWitness, OptimizationStatus, PointBounds,
    QualificationEvidence, qualify_result,
};

/// Distribution of a trial step before reflection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AnnealingVisiting {
    /// Isotropic Gaussian steps.
    #[default]
    Gaussian,
    /// Multivariate Cauchy steps.
    Cauchy,
    /// Multivariate Student steps with the selected visiting index.
    Tsallis,
}

impl AnnealingVisiting {
    /// Visiting laws in declaration order.
    pub const ALL: [Self; 3] = [Self::Gaussian, Self::Cauchy, Self::Tsallis];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Cauchy => "cauchy",
            Self::Tsallis => "tsallis",
        }
    }

    /// Parse a shared name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|law| designopt_core::choice_names::choice_name_matches(name, law.as_str()))
    }
}
designopt_core::assert_choice_names!(AnnealingVisiting);

/// Temperature sequence within a cooling cycle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AnnealingSchedule {
    /// Multiply the initial temperature by `ln(2) / ln(k + 1)` at block `k`.
    Logarithmic,
    /// Multiply the preceding temperature by the cooling rate.
    #[default]
    Geometric,
    /// Cool with the visiting index.
    Tsallis,
}

impl AnnealingSchedule {
    /// Cooling laws in declaration order.
    pub const ALL: [Self; 3] = [Self::Logarithmic, Self::Geometric, Self::Tsallis];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logarithmic => "logarithmic",
            Self::Geometric => "geometric",
            Self::Tsallis => "tsallis",
        }
    }

    /// Parse a shared name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|law| designopt_core::choice_names::choice_name_matches(name, law.as_str()))
    }
}
designopt_core::assert_choice_names!(AnnealingSchedule);

/// Controls for [`simulated_annealing`].
#[derive(Clone, Debug)]
pub struct SimulatedAnnealingOptions {
    /// Visiting distribution. Defaults to Gaussian.
    pub visiting: AnnealingVisiting,
    /// Cooling law. Defaults to geometric.
    pub schedule: AnnealingSchedule,
    /// Finite positive temperature in merit units. Defaults to 1. Use a typical uphill cost.
    pub initial_temperature: f64,
    /// Step multiplier in bound widths, in `(0, 1]`. Defaults to 0.25.
    pub step_scale: f64,
    /// Index in `(1, 3)` for Tsallis visits and cooling. Defaults to 2.62.
    /// Use 2 for inverse-time cooling. Values close to 3 risk overflow.
    pub visiting_q: f64,
    /// Finite acceptance index. Defaults to 1 for Metropolis.
    /// Values below 1 impose an uphill cutoff. Values above 1 permit more uphill moves.
    pub acceptance_q: f64,
    /// Multiplier in `(0, 1)` for geometric cooling. Defaults to 0.9.
    /// Faster cooling shortens a cycle but can trap the search.
    pub cooling_rate: f64,
    /// Positive number of trials per temperature. Defaults to 10.
    pub block_size: usize,
    /// End a cycle when the next relative temperature falls below this ratio in `(0, 1)`.
    /// Its product with the initial temperature must be representably positive. Defaults to 1e-8.
    pub reanneal_ratio: f64,
    /// Additional cycles after the first. Defaults to 1.
    pub max_reanneals: usize,
    /// Maximum completed blocks across all cycles. Defaults to 1000. Zero evaluates only the start.
    pub max_iterations: usize,
    /// Total objective and nonlinear constraint rows including local runs.
    /// Defaults to 100,000. Zero denies all rows.
    pub max_evaluations: usize,
    /// Outer merit policy. The default compares raw scalar objectives.
    pub evaluation: EvaluationOptions,
    /// Local solver and its own options, including any seed. Defaults to `None`.
    /// A strictly improving trial starts a run if its start and an outer endpoint check fit.
    pub local_solver: Option<Box<PointSolver>>,
    /// Seed of the annealing stream. Defaults to 0.
    pub seed: u64,
    /// Keep selected block records. Defaults to true. Progress callbacks receive every block.
    pub retain_history: bool,
    /// Positive spacing of retained blocks. The first and latest also stay. Defaults to 1.
    pub history_stride: usize,
    /// Positive cap on recent records. Defaults to `None` for no cap.
    pub history_limit: Option<usize>,
    /// Keep the best merit decomposition in block records. Defaults to false.
    /// This costs memory and runs merit policies even with zero penalty.
    pub retain_evaluations: bool,
}

impl Default for SimulatedAnnealingOptions {
    fn default() -> Self {
        Self {
            visiting: AnnealingVisiting::Gaussian,
            schedule: AnnealingSchedule::Geometric,
            initial_temperature: 1.0,
            step_scale: 0.25,
            visiting_q: 2.62,
            acceptance_q: 1.0,
            cooling_rate: 0.9,
            block_size: 10,
            reanneal_ratio: 1e-8,
            max_reanneals: 1,
            max_iterations: 1000,
            max_evaluations: 100_000,
            evaluation: EvaluationOptions::default(),
            local_solver: None,
            seed: 0,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_evaluations: false,
        }
    }
}

impl SimulatedAnnealingOptions {
    /// Check the field domains and the selected local solver before drawing any trial.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or an ineligible local solver.
    pub fn validate(&self) -> Result<()> {
        for (valid, message) in [
            (
                self.initial_temperature.is_finite() && self.initial_temperature > 0.0,
                "initial_temperature must be finite and positive",
            ),
            (
                self.step_scale > 0.0 && self.step_scale <= 1.0,
                "step_scale must lie in (0, 1]",
            ),
            (
                self.visiting_q > 1.0 && self.visiting_q < 3.0,
                "visiting_q must lie in (1, 3)",
            ),
            (self.acceptance_q.is_finite(), "acceptance_q must be finite"),
            (
                self.cooling_rate > 0.0 && self.cooling_rate < 1.0,
                "cooling_rate must lie in (0, 1)",
            ),
            (
                self.reanneal_ratio > 0.0 && self.reanneal_ratio < 1.0,
                "reanneal_ratio must lie in (0, 1)",
            ),
            (
                self.initial_temperature * self.reanneal_ratio > 0.0,
                "reanneal_ratio times initial_temperature must be positive",
            ),
            (self.block_size > 0, "block_size must be a positive integer"),
            (self.history_stride > 0, "history_stride must be positive"),
            (
                self.history_limit != Some(0),
                "history_limit must be positive",
            ),
        ] {
            if !valid {
                return Err(DesignOptError::InvalidInput(message.into()));
            }
        }
        self.evaluation.validate()?;
        if let Some(solver) = &self.local_solver {
            validate_local_solver(solver)?;
        }
        Ok(())
    }

    fn relative_temperature(&self, block: usize) -> f64 {
        match self.schedule {
            AnnealingSchedule::Geometric => self.cooling_rate.powf((block - 1) as f64),
            AnnealingSchedule::Logarithmic => LN_2 / (block as f64).ln_1p(),
            AnnealingSchedule::Tsallis if self.visiting_q == 2.0 => 1.0 / block as f64,
            AnnealingSchedule::Tsallis => {
                let power = self.visiting_q - 1.0;
                (power * LN_2).exp_m1() / (power * (block as f64).ln_1p()).exp_m1()
            }
        }
    }
}

/// One completed temperature block. The current design can be worse than the best.
#[derive(Clone, Debug, Serialize)]
pub struct SimulatedAnnealingIteration {
    /// One-based block number across cycles.
    pub iteration: usize,
    /// Best outer design so far, in physical coordinates.
    pub point: Array1<f64>,
    /// Outer merit of the best design.
    pub objective_value: f64,
    /// Best decomposition when `retain_evaluations` is true.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Temperature of this block in merit units.
    pub temperature: f64,
    /// Fraction of accepted trial moves, excluding local search.
    pub acceptance_rate: f64,
    /// Whether a new cycle started this block after the first cycle.
    pub reannealed: bool,
    /// Design at the end of the block.
    pub current_point: Array1<f64>,
    /// Outer merit of `current_point`.
    pub current_objective: f64,
    /// Cumulative work, including local runs.
    pub counts: EvaluationCounts,
    /// Seconds since the solver began.
    pub elapsed_seconds: f64,
}

/// Observe each completed block and return true to stop before the block's other stop tests.
pub type SimulatedAnnealingProgressCallback<'a> =
    dyn FnMut(&SimulatedAnnealingIteration) -> bool + 'a;

/// Best outer observation and the separate evidence of all local searches.
#[derive(Clone, Debug)]
pub struct SimulatedAnnealingResult {
    /// Best design, including improvements in an unfinished block. The start if no design fits.
    pub point: Array1<f64>,
    /// Outer merit, or `None` without a complete initial observation.
    pub objective_value: Option<f64>,
    /// Projected start.
    pub initial_point: Array1<f64>,
    /// Outer merit of the start, or `None` if the budget denied it.
    pub initial_objective_value: Option<f64>,
    /// Residuals observed with the best merit. Absent without constraints or an observation.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Reason for termination after qualification.
    pub status: OptimizationStatus,
    /// Termination before qualification.
    pub solver_status: OptimizationStatus,
    /// Always false. Schedule completion and local convergence cannot certify a global minimum.
    pub success: bool,
    /// Whether the iteration or evaluation limit stopped the search.
    pub budget_exhausted: bool,
    /// Feasibility of the retained observation, unavailable if the start was denied.
    pub feasible: Option<bool>,
    /// Largest raw residual violation. Zero for a box-only observation, absent without one.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Completed blocks before history thinning.
    pub n_iterations: usize,
    /// Total work. Each local run counts as one subproblem in addition to its own subproblems.
    pub counts: EvaluationCounts,
    /// Elapsed seconds, including model calls and progress callbacks.
    pub elapsed_seconds: f64,
    /// Selected block records in order.
    pub history: Vec<SimulatedAnnealingIteration>,
    /// Every local start, result and cost, even during an interrupted block.
    pub local_runs: Vec<LocalRunRecord>,
    /// Generator before the first draw. The same seed replays a run with deterministic callbacks.
    pub initial_rng_state: ChaCha8Rng,
}

// Box-Muller transform of two independent uniform draws.
fn normal(rng: &mut ChaCha8Rng) -> f64 {
    let radius = (-2.0 * (-rng.random::<f64>()).ln_1p()).sqrt();
    radius * (TAU * rng.random::<f64>()).cos()
}

// A chi-square draw is twice a unit-scale gamma draw with shape degrees / 2.
// For shape below one, sample at shape + 1 and multiply by U^(1/shape).
fn chi_square(degrees: f64, rng: &mut ChaCha8Rng) -> f64 {
    let shape = degrees / 2.0;
    let (shape, factor) = if shape < 1.0 {
        (shape + 1.0, (1.0 - rng.random::<f64>()).powf(1.0 / shape))
    } else {
        (shape, 1.0)
    };
    // Marsaglia and Tsang's rejection sampler for shape >= 1.
    let d = shape - 1.0 / 3.0;
    loop {
        let x = normal(rng);
        let root = 1.0 + x / (9.0 * d).sqrt();
        if root <= 0.0 {
            continue;
        }
        let v = root.powi(3);
        if (-rng.random::<f64>()).ln_1p() < x * x / 2.0 + d * (v.ln() - (v - 1.0)) {
            return 2.0 * d * v * factor;
        }
    }
}

fn visit(
    current: &Array1<f64>,
    bounds: &PointBounds,
    ratio: f64,
    options: &SimulatedAnnealingOptions,
    rng: &mut ChaCha8Rng,
) -> Option<Array1<f64>> {
    let scale = options.step_scale
        * match options.visiting {
            AnnealingVisiting::Gaussian => ratio.sqrt() / SQRT_2,
            law => {
                let q = if law == AnnealingVisiting::Cauchy {
                    2.0
                } else {
                    options.visiting_q
                };
                let degrees = (3.0 - q) / (q - 1.0);
                let denominator = ((q - 1.0) * chi_square(degrees, rng)).sqrt();
                ratio.powf(1.0 / (3.0 - q)) / denominator
            }
        };
    if !scale.is_finite() || scale == 0.0 {
        return None;
    }
    let mut point = current.clone();
    for (i, coordinate) in point.iter_mut().enumerate() {
        let (lo, hi) = (bounds.lower()[i], bounds.upper()[i]);
        if lo < hi {
            let width = hi - lo;
            let unit = (*coordinate - lo) / width;
            // Reduce long steps first, so that adding the step preserves the current digits.
            let step = scale * normal(rng);
            let folded = (unit + step % 2.0).rem_euclid(2.0);
            *coordinate = (lo + width * folded.min(2.0 - folded)).clamp(lo, hi);
        }
    }
    Some(point)
}

fn accept(
    merit: f64,
    current: f64,
    temperature: f64,
    acceptance_q: f64,
    rng: &mut ChaCha8Rng,
) -> bool {
    if !merit.is_finite() {
        return false;
    }
    if merit <= current {
        return true;
    }
    let increase = merit - current;
    let cost = if increase.is_infinite() {
        // Opposite signs can overflow the difference before division by a large temperature.
        merit / temperature - current / temperature
    } else {
        increase / temperature
    };
    let power = acceptance_q - 1.0;
    let log_probability = if power == 0.0 {
        -cost
    } else if power * cost <= -1.0 {
        return false;
    } else if (power * cost).is_infinite() {
        // A heavy-tailed law can still assign an appreciable probability.
        let log_increase = if increase.is_finite() {
            increase.ln()
        } else {
            (merit / 2.0 - current / 2.0).ln() + LN_2
        };
        -(power.ln() + log_increase - temperature.ln()) / power
    } else {
        -(power * cost).ln_1p() / power
    };
    (-rng.random::<f64>()).ln_1p() < log_probability
}

#[derive(Clone)]
struct Observation {
    point: Array1<f64>,
    merit: f64,
    constraints: Option<ConstraintResiduals>,
    evaluation: Option<ObjectiveEvaluation>,
}

// Both callbacks belong to one admitted outer observation.
fn observe(
    problem: &mut PointProblem<'_, '_>,
    point: Array1<f64>,
    options: &SimulatedAnnealingOptions,
    mut reservation: EvaluationReservation,
) -> Result<Observation> {
    let rows = point.view().insert_axis(Axis(0));
    let raw = objective_channel(problem.objective, rows, &mut reservation)?;
    let reject = problem.objective.allows_positive_infinity()
        || problem
            .constraints
            .as_ref()
            .is_some_and(|c| c.nonfinite_policy == NonfiniteModelPolicy::Reject);
    if !(raw[0].is_finite() || reject && raw[0] == f64::INFINITY) {
        return Err(DesignOptError::Evaluation(
            "objective returned non-finite values".into(),
        ));
    }
    let constraints = match problem.constraints.as_deref_mut() {
        Some(source) => source.evaluate_channel(rows, &mut reservation)?.pop(),
        None => None,
    };
    let record = merit_record(
        point.view(),
        raw.view(),
        constraints.as_ref(),
        &options.evaluation,
        options.retain_evaluations,
    )?;
    Ok(Observation {
        point,
        merit: record.objective,
        constraints,
        evaluation: options.retain_evaluations.then_some(record),
    })
}

/// Minimize a scalar merit over a finite continuous box.
///
/// The problem supplies one finite starting row and optional nonlinear constraints.
/// The solver projects the start into the bounds. The smaller of the problem and
/// option budgets covers all callback rows. A local search uses the remaining
/// budget after reservation of a complete outer evaluation of its endpoint.
/// The progress callback sees every completed temperature block.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, integer coordinates, an invalid
/// start or nonfinite widths. Model, merit and local solver errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{OptimizationStatus, PointBounds};
/// use designopt_point::simulated_annealing::{SimulatedAnnealingOptions, simulated_annealing};
/// use designopt_point::workflow::PointProblem;
/// use ndarray::{ArrayView1, array};
///
/// let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2));
/// let bounds = PointBounds::new(array![0.0], array![1.0])?;
/// let mut problem = PointProblem::new(&mut cost, bounds, array![0.8].view());
/// let options = SimulatedAnnealingOptions { seed: 7, max_iterations: 80, ..Default::default() };
/// let result = simulated_annealing(&mut problem, &options, None)?;
/// assert_eq!(result.status, OptimizationStatus::MaxIterations);
/// assert!((result.point[0] - 0.3).abs() < 0.01);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn simulated_annealing(
    problem: &mut PointProblem<'_, '_>,
    options: &SimulatedAnnealingOptions,
    mut progress: Option<&mut SimulatedAnnealingProgressCallback<'_>>,
) -> Result<SimulatedAnnealingResult> {
    let started = Instant::now();
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "simulated-annealing does not support integer_variables".into(),
        ));
    }
    if problem.initial_design.dim() != (1, problem.bounds.dimension())
        || problem.initial_design.iter().any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "simulated-annealing requires exactly one finite initial design matching the bounds"
                .into(),
        ));
    }
    if problem.bounds.lengths().iter().any(|w| !w.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "simulated-annealing requires finite bounds and widths".into(),
        ));
    }
    let initial_point = problem.bounds.clip(problem.initial_design.row(0))?;
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    let initial_rng_state = rng.clone();
    let mut history = VecDeque::new();
    let mut local_runs = Vec::new();
    let mut n_iterations = 0;
    let mut work = EvaluationCounts::default();
    let limit = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let constraint_rows = usize::from(problem.constraints.is_some());
    let mut best = match ledger.reserve(1, constraint_rows) {
        Ok(reservation) => Some(observe(
            problem,
            initial_point.clone(),
            options,
            reservation,
        )?),
        Err(_) => None,
    };
    let initial_objective_value = best.as_ref().map(|b| b.merit);
    let mut status = OptimizationStatus::MaxEvaluations;
    if let Some(best) = &mut best
        && ledger.remaining() != Some(0)
    {
        status = OptimizationStatus::MaxIterations;
        let mut current = best.clone();
        let mut block = 1;
        let mut reanneals = 0;
        let mut ratio = 1.0;
        'blocks: for iteration in 1..=options.max_iterations {
            let temperature = options.initial_temperature * ratio;
            let mut accepted = 0usize;
            for _ in 0..options.block_size {
                let Ok(reservation) = ledger.reserve(1, constraint_rows) else {
                    status = OptimizationStatus::MaxEvaluations;
                    break 'blocks;
                };
                let Some(point) = visit(&current.point, &problem.bounds, ratio, options, &mut rng)
                else {
                    status = OptimizationStatus::NumericalError;
                    break 'blocks;
                };
                let trial = observe(problem, point, options, reservation)?;
                if !accept(
                    trial.merit,
                    current.merit,
                    temperature,
                    options.acceptance_q,
                    &mut rng,
                ) {
                    continue;
                }
                accepted += 1;
                current = trial;
                if current.merit >= best.merit {
                    continue;
                }
                *best = current.clone();
                let Some(solver) = &options.local_solver else {
                    continue;
                };
                if ledger
                    .remaining()
                    .is_some_and(|rows| rows < 2 * (1 + constraint_rows))
                {
                    continue;
                }

                // Keep one outer evaluation available even if the local search exhausts its cap.
                let Ok(check) = ledger.reserve(1, constraint_rows) else {
                    status = OptimizationStatus::MaxEvaluations;
                    break 'blocks;
                };
                let run = run_local(problem, best.point.view(), solver, &ledger)?;
                work.gradient += run.counts.gradient;
                work.hessian += run.counts.hessian;
                work.hessian_vector_products += run.counts.hessian_vector_products;
                work.subproblems += 1 + run.counts.subproblems;
                if run.result.objective_value.is_some_and(|f| !f.is_nan())
                    && problem.bounds.contains(run.result.point.view())
                {
                    let endpoint = observe(problem, run.result.point.clone(), options, check)?;
                    if endpoint.merit < best.merit {
                        current = endpoint;
                        *best = current.clone();
                    }
                }
                local_runs.push(run);
            }

            n_iterations = iteration;
            if options.retain_history || progress.is_some() {
                let record = SimulatedAnnealingIteration {
                    iteration,
                    point: best.point.clone(),
                    objective_value: best.merit,
                    evaluation: best.evaluation.clone(),
                    temperature,
                    acceptance_rate: accepted as f64 / options.block_size as f64,
                    reannealed: block == 1 && reanneals > 0,
                    current_point: current.point.clone(),
                    current_objective: current.merit,
                    counts: counts(&ledger, work),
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
                    break;
                }
            }
            if ledger.remaining() == Some(0) {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
            if iteration == options.max_iterations {
                break;
            }
            block += 1;
            ratio = options.relative_temperature(block);
            if ratio < options.reanneal_ratio {
                if reanneals == options.max_reanneals {
                    status = OptimizationStatus::EvaluationsCompleted;
                    break;
                }
                reanneals += 1;
                current = best.clone();
                block = 1;
                ratio = 1.0;
            }
        }
    }

    let (point, objective_value, final_constraints) = match best {
        Some(best) => (best.point, Some(best.merit), best.constraints),
        None => (initial_point.clone(), None, None),
    };
    let witness = if objective_value.is_some() {
        let feasible = match (&problem.constraints, &final_constraints) {
            (Some(source), Some(residuals)) => residuals.feasible(&source.tolerances)?,
            (None, None) => true,
            _ => {
                return Err(DesignOptError::Numerical(
                    "annealing lost the best constraint witness".into(),
                ));
            }
        };
        Some(ObservationWitness::new(
            point.clone(),
            objective_value,
            feasible,
            Some(
                final_constraints
                    .as_ref()
                    .map_or(0.0, ConstraintResiduals::violation),
            ),
        )?)
    } else {
        None
    };
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |w| {
            QualificationEvidence::Known(w.feasible)
        });
    let verdict = qualify_result(status, false, evidence, ledger.exhausted());
    let message = match verdict.status {
        OptimizationStatus::MaxIterations => "The temperature block limit was reached.",
        OptimizationStatus::MaxEvaluations => "The row budget stopped annealing.",
        OptimizationStatus::NumericalError => "The visiting scale is not representable.",
        OptimizationStatus::Stopped => "The progress callback requested termination.",
        OptimizationStatus::EvaluationsCompleted => "The cooling schedule ended.",
        _ => unreachable!("annealing has no other stop tests"),
    };
    Ok(SimulatedAnnealingResult {
        point,
        objective_value,
        initial_point,
        initial_objective_value,
        final_constraints,
        status: verdict.status,
        solver_status: verdict.solver_status,
        success: verdict.success,
        budget_exhausted: matches!(
            verdict.status,
            OptimizationStatus::MaxIterations | OptimizationStatus::MaxEvaluations
        ),
        feasible: verdict.feasible,
        constraint_violation: witness.and_then(|w| w.constraint_violation),
        message: message.into(),
        n_iterations,
        counts: counts(&ledger, work),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: history.into(),
        local_runs,
        initial_rng_state,
    })
}

fn counts(ledger: &EvaluationLedger, work: EvaluationCounts) -> EvaluationCounts {
    EvaluationCounts {
        gradient: work.gradient,
        hessian: work.hessian,
        hessian_vector_products: work.hessian_vector_products,
        subproblems: work.subproblems,
        ..ledger.counts()
    }
}
