//! Multistart search in a finite continuous box.
//!
//! Starts in a basin of attraction lead a local solver to the same solution.
//! The first batch includes the supplied designs. Uniform draws fill its remaining rows.
//! Starting at every usable sample gives the most coverage of that batch.
//!
//! Multi-level single linkage (MLSL, Rinnooy Kan and Timmer, 1987) screens all
//! accumulated samples. For N samples in a box of free dimension n and volume V,
//! the critical ball has volume V sigma log(N) / N. A strictly better sample
//! within this distance blocks a start. As the radius shrinks, an older sample
//! can become eligible. The distances use design units, so coordinate scales matter.
//!
//! Scatter search starts at the best initial trial. It keeps a reference set of
//! low-merit and widely separated points. Later batches interpolate and extrapolate
//! along reference lines, clip to bounds and add uniform draws. The merit filter
//! of Ugray et al. (2007) relaxes its threshold after repeated rejections. The
//! distance filter approximates each feasible basin by a ball. Its radius scales
//! with the longest observed trip from a start to that candidate.
//!
//! Each local solver uses its own policy. Samples and freshly scored local endpoints
//! compete under a common outer policy. Scatter screening adds a fixed penalty per
//! unit of summed absolute violation. This heuristic requires no local multipliers.
//! Screening can miss better solutions.
//!
//! The optional posterior mean (Boender and Rinnooy Kan, 1987) assumes independent
//! uniform starts and deterministic convergence to isolated minima. It uses a flat
//! prior on their number and uniform prior basin proportions. If s runs find w
//! minima, the estimated total is w (s - 1) / (s - w - 2). A local stop test
//! cannot verify those assumptions. An endpoint can be a saddle point. Neither
//! the estimate nor the search certifies global optimality.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::constrained::ConstraintResiduals;
use crate::local_run::{LocalRunRecord, local_row_cap, run_local, validate_local_solver};
use crate::population::{
    ConstraintSelection, PopulationFeasibilityOptions, physical_violation,
    validate_feasibility_options,
};
use crate::results::retain_record;
use crate::workflow::{PointProblem, PointSolver};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, ObjectiveEvaluation,
    ObjectiveEvaluator, ObservationWitness, OptimizationStatus, QualificationEvidence,
    qualify_result,
};

/// How the outer search chooses local starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StartSelection {
    /// Start at every finite sample.
    #[default]
    All,
    /// Apply multi-level single linkage to the accumulated samples.
    Mlsl,
    /// Combine reference points and filter by merit and distance.
    ScatterSearch,
}

impl StartSelection {
    /// All selection rules in declaration order.
    pub const ALL: [Self; 3] = [Self::All, Self::Mlsl, Self::ScatterSearch];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Mlsl => "mlsl",
            Self::ScatterSearch => "scatter-search",
        }
    }

    /// Parse a shared selection name, returning None for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["all", "mlsl", "scatter-search"]) {
            Some("all") => Some(Self::All),
            Some("mlsl") => Some(Self::Mlsl),
            Some("scatter-search") => Some(Self::ScatterSearch),
            _ => None,
        }
    }
}
designopt_core::assert_choice_names!(StartSelection);

/// Controls for [`multistart()`].
#[derive(Clone, Debug)]
pub struct MultistartOptions {
    /// Selection rule. Default `All`. Screening saves local runs but can miss a basin.
    pub start_selection: StartSelection,
    /// Local scalar solver and its own options. Default Nelder-Mead.
    pub local_solver: Box<PointSolver>,
    /// Samples per batch. At least the number of initial rows and at least one.
    /// Scatter search requires at least two. Its reference set holds at most
    /// `max(2, floor(sqrt(batch_size)))` designs. Default 8.
    pub batch_size: usize,
    /// Maximum batches, including their local runs. Positive. Default 4.
    pub max_iterations: usize,
    /// Objective and nonlinear constraint rows together. Zero denies all work.
    /// Each run reserves a fresh outer observation for its endpoint. Default 100000.
    pub max_evaluations: usize,
    /// Positive finite MLSL volume factor. Larger balls block more starts. Default 4.
    pub sigma: f64,
    /// Positive finite scatter penalty per unit violation. Default 1000.
    pub penalty_weight: f64,
    /// Positive finite scatter basin radius factor. Larger radii can exclude
    /// nearby solutions. Default 0.75.
    pub distance_factor: f64,
    /// Positive number of consecutive merit rejections before relaxation. Default 20.
    pub wait_cycle: usize,
    /// Positive finite relaxation as a fraction of one plus the threshold magnitude.
    /// Default 0.2.
    pub threshold_factor: f64,
    /// Finite nonnegative Euclidean distance for merging endpoints in design units.
    /// Default 1e-6.
    pub candidate_tolerance: f64,
    /// Estimate the number of unseen minima. Requires [StartSelection::All]. Default false.
    pub estimate_unseen: bool,
    /// Compare tolerance-adjusted constraint excess before merit, or compare merit
    /// alone. Default [ConstraintSelection::FeasibleFirst].
    pub constraint_selection: ConstraintSelection,
    /// Outer merit policy. Constraint terms require [ConstraintSelection::ScalarMerit].
    /// The problem supplies a scalar objective. Default raw objective.
    pub evaluation: EvaluationOptions,
    /// Seed of the outer ChaCha8 stream. Default 0.
    pub seed: u64,
    /// Retain batch records independently of the progress callback. Default true.
    pub retain_history: bool,
    /// Positive history spacing. Keep the first and latest records too. Default 1.
    pub history_stride: usize,
    /// Positive cap on recent records. Default None keeps all selected records.
    pub history_limit: Option<usize>,
    /// Keep incumbent merit decompositions in iteration records. This evaluates
    /// penalty and barrier policies even at zero weight. Default false.
    pub retain_evaluations: bool,
}

impl Default for MultistartOptions {
    fn default() -> Self {
        Self {
            start_selection: StartSelection::All,
            local_solver: Box::new(PointSolver::NelderMead(Default::default())),
            batch_size: 8,
            max_iterations: 4,
            max_evaluations: 100_000,
            sigma: 4.0,
            penalty_weight: 1000.0,
            distance_factor: 0.75,
            wait_cycle: 20,
            threshold_factor: 0.2,
            candidate_tolerance: 1e-6,
            estimate_unseen: false,
            constraint_selection: ConstraintSelection::FeasibleFirst,
            evaluation: EvaluationOptions::default(),
            seed: 0,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_evaluations: false,
        }
    }
}

impl MultistartOptions {
    /// Check the controls before sampling.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or an incompatible solver or policy.
    pub fn validate(&self) -> Result<()> {
        validate_local_solver(&self.local_solver)?;
        if self.batch_size == 0
            || (self.start_selection == StartSelection::ScatterSearch && self.batch_size < 2)
        {
            return Err(DesignOptError::InvalidInput(
                "batch_size must be positive and at least two for scatter-search".into(),
            ));
        }
        if self.max_iterations == 0
            || self.wait_cycle == 0
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput("max_iterations, wait_cycle, history_stride and a supplied history_limit must be positive".into()));
        }
        for (name, value) in [
            ("sigma", self.sigma),
            ("penalty_weight", self.penalty_weight),
            ("distance_factor", self.distance_factor),
            ("threshold_factor", self.threshold_factor),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        if !self.candidate_tolerance.is_finite() || self.candidate_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "candidate_tolerance must be finite and nonnegative".into(),
            ));
        }
        if self.estimate_unseen && self.start_selection != StartSelection::All {
            return Err(DesignOptError::InvalidInput(
                "estimate_unseen requires start_selection all".into(),
            ));
        }
        validate_feasibility_options(
            &PopulationFeasibilityOptions {
                evaluation: self.evaluation.clone(),
                constraint_selection: self.constraint_selection,
                ..Default::default()
            },
            true,
        )
    }
}

/// A completed batch and the best outer observation so far.
#[derive(Clone, Debug, Serialize)]
pub struct MultistartIteration {
    /// One-based batch number.
    pub iteration: usize,
    /// Best outer design through this batch.
    pub point: Array1<f64>,
    /// Outer merit at that observation.
    pub objective_value: f64,
    /// Optional merit decomposition of that observation.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Newly evaluated trials, one design per row.
    pub samples: Array2<f64>,
    /// Outer merits in sample order.
    pub sample_objectives: Array1<f64>,
    /// Starts in call order. MLSL can select older samples.
    pub starts: Array2<f64>,
    /// MLSL radius in design units. None for other policies.
    pub critical_distance: Option<f64>,
    /// Scatter threshold after this batch. None when unavailable or unused.
    pub merit_threshold: Option<f64>,
    /// Cumulative work, including nested solves.
    pub counts: EvaluationCounts,
    /// Wall time through this batch in seconds.
    pub elapsed_seconds: f64,
}

/// Return true to stop after the completed batch.
pub type MultistartProgressCallback<'a> = dyn FnMut(&MultistartIteration) -> bool + 'a;

/// Best outer observation and local evidence of a multistart search.
#[derive(Clone, Debug)]
pub struct MultistartResult {
    /// Best sampled or rescored design. The first supplied design or lower bound
    /// serves as a placeholder when no observation fits.
    pub point: Array1<f64>,
    /// Outer merit, or None without an observation.
    pub objective_value: Option<f64>,
    /// Residuals observed with the accepted merit. None without constraints or an observation.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Returned status after qualification.
    pub status: OptimizationStatus,
    /// Outer termination reason before qualification.
    pub solver_status: OptimizationStatus,
    /// Always false because multistart has no global certificate.
    pub success: bool,
    /// Observed feasibility, unavailable without an observation.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess. None when feasibility is unavailable.
    pub constraint_violation: Option<f64>,
    /// Human-readable reason for stopping.
    pub message: String,
    /// Number of completed batches before history thinning.
    pub n_iterations: usize,
    /// Outer work, including local solves and fresh endpoint observations.
    pub counts: EvaluationCounts,
    /// First sample or the unevaluated placeholder.
    pub initial_point: Array1<f64>,
    /// First sample's outer merit. None when unavailable.
    pub initial_objective_value: Option<f64>,
    /// Random stream before the first draw.
    pub initial_rng_state: ChaCha8Rng,
    /// Retained completed batches.
    pub history: Vec<MultistartIteration>,
    /// Every attempted local solve with its own status, costs and evidence.
    pub local_runs: Vec<LocalRunRecord>,
    /// Indices of distinct finite endpoints in increasing outer rank. An endpoint
    /// must lie beyond the candidate tolerance of all earlier representatives.
    pub candidate_indices: Vec<usize>,
    /// Posterior mean of the number of unseen minima. Only uniform draws count.
    /// None when disabled, any draw lacks a feasible converged result or the mean
    /// does not exist. This estimate gives no certificate.
    pub estimated_unseen_minima: Option<f64>,
    /// Wall time in seconds.
    pub elapsed_seconds: f64,
}

impl MultistartResult {
    /// Iterate over distinct candidates with their original local evidence.
    pub fn candidates(&self) -> impl ExactSizeIterator<Item = &LocalRunRecord> {
        self.candidate_indices
            .iter()
            .map(|&index| &self.local_runs[index])
    }
}

type Rank = (f64, f64);

struct Incumbent {
    rank: Rank,
    witness: ObservationWitness,
    constraints: Option<ConstraintResiduals>,
    evaluation: Option<ObjectiveEvaluation>,
}

#[derive(Clone)]
struct Sample {
    point: Array1<f64>,
    rank: Rank,
    merit: f64,
    feasible: bool,
    row: usize,
    started: bool,
    nearest_better: f64,
}

/// Evaluate a batch that fits the remaining rows. Keep the actual accepted residuals.
fn observe(
    problem: &mut PointProblem<'_, '_>,
    options: &MultistartOptions,
    ledger: &EvaluationLedger,
    points: ArrayView2<'_, f64>,
    best: &mut Option<Incumbent>,
) -> Result<(Array1<f64>, Vec<Sample>)> {
    let mut evaluator = ObjectiveEvaluator::new(
        problem.objective,
        problem.constraints.as_deref_mut(),
        options.evaluation.clone(),
    )?;
    let (values, residuals, records) = if options.retain_evaluations {
        let (values, records) = evaluator.evaluate(points)?;
        (values, None, Some(records))
    } else {
        let (values, residuals) = evaluator.values_and_constraints(points)?;
        (values, Some(residuals), None)
    };
    ledger.charge(&evaluator.counts());
    let mut samples = Vec::with_capacity(points.nrows());
    for (row, point) in points.rows().into_iter().enumerate() {
        let evaluation = records.as_ref().map(|records| &records[row]);
        let constraints = problem.constraints.as_ref().map(|source| {
            let residual = match &residuals {
                Some(observed) => &observed[row],
                None => evaluation
                    .and_then(|record| record.constraints.as_ref())
                    .expect("constraint source has residuals"),
            };
            (residual, &source.tolerances)
        });
        let excess = constraints.map_or(0.0, |(r, t)| physical_violation(r, t));
        let feasible = excess == 0.0;
        let value = values[row];
        let rank = match options.constraint_selection {
            ConstraintSelection::FeasibleFirst => (excess, value),
            ConstraintSelection::ScalarMerit => (0.0, value),
        };
        if best
            .as_ref()
            .is_none_or(|old| value.is_finite() && (!old.rank.1.is_finite() || rank < old.rank))
        {
            let violation = constraints.map_or(0.0, |(r, _)| r.violation());
            *best = Some(Incumbent {
                rank,
                witness: ObservationWitness::new(
                    point.to_owned(),
                    Some(value),
                    feasible,
                    Some(violation),
                )?,
                constraints: constraints.map(|(r, _)| r.clone()),
                evaluation: evaluation.cloned(),
            });
        }
        if !value.is_finite() {
            continue;
        }
        let mut merit = value;
        if options.start_selection == StartSelection::ScatterSearch
            && let Some((r, _)) = constraints
        {
            let violations = r.inequality.iter().map(|c| c.max(0.0)).sum::<f64>()
                + r.equality.iter().map(|h| h.abs()).sum::<f64>();
            merit += options.penalty_weight * violations;
        }
        samples.push(Sample {
            point: point.to_owned(),
            rank,
            merit,
            feasible,
            row,
            started: false,
            nearest_better: f64::INFINITY,
        });
    }
    Ok((values, samples))
}

/// Hypotenuse accumulation avoids overflow from squaring large differences.
fn distance(a: &Array1<f64>, b: &Array1<f64>, scale: f64) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |norm, (x, y)| norm.hypot((x - y) * scale))
}

/// Use the log volume so that the product of side lengths need not fit.
fn critical_distance(widths: &Array1<f64>, count: usize, sigma: f64) -> Result<f64> {
    let free = widths.iter().filter(|&&w| w > 0.0);
    let dimension = free.clone().count();
    if dimension == 0 || count == 1 {
        return Ok(0.0);
    }
    let n = dimension as f64;
    let log_volume = free.map(|w| w.ln()).sum::<f64>();
    let log_count = (count as f64).ln();
    let log_ball = log_volume + sigma.ln() + log_count.ln() - log_count;
    let radius =
        ((log_ball + libm::lgamma(1.0 + n / 2.0)) / n - std::f64::consts::PI.ln() / 2.0).exp();
    if !radius.is_finite() {
        return Err(DesignOptError::InvalidInput(
            "MLSL critical distance exceeds f64. Rescale bounds or sigma.".into(),
        ));
    }
    Ok(radius)
}

/// Each new pair can shrink the worse sample's distance to its nearest blocker.
fn linkage_starts(archive: &mut Vec<Sample>, samples: Vec<Sample>, radius: f64) -> Vec<Sample> {
    for mut sample in samples {
        for other in archive.iter_mut() {
            if sample.rank == other.rank {
                continue;
            }
            let (worse, better) = if sample.rank > other.rank {
                (&mut sample, &*other)
            } else {
                (other, &sample)
            };
            if !worse.started {
                let gap = distance(&worse.point, &better.point, 1.0);
                worse.nearest_better = worse.nearest_better.min(gap);
            }
        }
        archive.push(sample);
    }
    // A shrinking radius can release starts from an earlier batch.
    let mut selected = Vec::new();
    for sample in archive {
        if !sample.started && sample.nearest_better > radius {
            sample.started = true;
            selected.push(sample.clone());
        }
    }
    selected.sort_by(|a, b| a.rank.partial_cmp(&b.rank).expect("finite sample ranks"));
    selected
}

struct Scatter {
    reference: Vec<Sample>,
    scale: f64,
    threshold: Option<f64>,
    rejected: usize,
    basins: Vec<(Array1<f64>, f64)>,
}

impl Scatter {
    fn new(widths: &Array1<f64>) -> Self {
        // A common power of two preserves distances relative to each other even
        // when the box diagonal exceeds the representable range.
        let diagonal = widths.iter().fold(0.0_f64, |norm, &side| norm.hypot(side));
        let scale = if diagonal.is_finite() {
            1.0
        } else {
            let bits = usize::BITS - widths.len().leading_zeros();
            2.0_f64.powi(-((bits / 2 + 1) as i32))
        };
        Self {
            reference: Vec::new(),
            scale,
            threshold: None,
            rejected: 0,
            basins: Vec::new(),
        }
    }

    /// Keep the best half by merit, then maximize distance to the chosen set.
    fn update_reference(&mut self, trials: &[Sample], size: usize) {
        let mut pool = std::mem::take(&mut self.reference);
        pool.extend_from_slice(trials);
        pool.sort_by(|a, b| {
            a.merit
                .partial_cmp(&b.merit)
                .expect("finite screening merits")
        });
        let mut remaining = Vec::new();
        for sample in pool {
            if self.reference.len() >= size.div_ceil(2) {
                remaining.push(sample);
            } else if !self.reference.iter().any(|s| s.point == sample.point) {
                self.reference.push(sample);
            }
        }
        while self.reference.len() < size {
            let mut farthest = None;
            let mut largest = 0.0;
            for (i, sample) in remaining.iter().enumerate() {
                let nearest = self
                    .reference
                    .iter()
                    .map(|member| distance(&sample.point, &member.point, self.scale))
                    .fold(f64::INFINITY, f64::min);
                if nearest > largest {
                    largest = nearest;
                    farthest = Some(i);
                }
            }
            let Some(i) = farthest else {
                break;
            };
            self.reference.push(remaining.remove(i));
        }
    }

    /// Update the merit threshold even if the distance test rejects the trial.
    fn accepts(&mut self, trial: &Sample, options: &MultistartOptions) -> bool {
        if let Some(threshold) = self.threshold
            && trial.merit > threshold
        {
            self.rejected += 1;
            if self.rejected == options.wait_cycle {
                self.threshold = Some(
                    (threshold + options.threshold_factor * (1.0 + threshold.abs())).min(f64::MAX),
                );
                self.rejected = 0;
            }
            return false;
        }
        self.rejected = 0;
        self.threshold = Some(trial.merit);
        self.basins.iter().all(|(center, radius)| {
            distance(&trial.point, center, self.scale) >= options.distance_factor * radius
        })
    }

    /// A repeated feasible endpoint can increase the observed radius of its basin.
    fn add_basin(&mut self, run: &LocalRunRecord, tolerance: f64) {
        let endpoint = &run.result.point;
        let length = distance(&run.start, endpoint, self.scale);
        for (center, radius) in &mut self.basins {
            if distance(center, endpoint, 1.0) <= tolerance {
                *radius = radius.max(length);
                return;
            }
        }
        self.basins.push((endpoint.clone(), length));
    }
}

pub(crate) fn distinct(
    runs: &[LocalRunRecord],
    indices: impl IntoIterator<Item = usize>,
    tolerance: f64,
) -> Vec<usize> {
    let mut kept: Vec<usize> = Vec::new();
    for index in indices {
        let point = &runs[index].result.point;
        if kept
            .iter()
            .all(|&other| distance(point, &runs[other].result.point, 1.0) > tolerance)
        {
            kept.push(index);
        }
    }
    kept
}

/// Sample uniformly, except for supplied starts and scatter combinations.
fn draw_batch(
    problem: &PointProblem<'_, '_>,
    reference: &[Sample],
    given: usize,
    count: usize,
    rng: &mut ChaCha8Rng,
) -> Array2<f64> {
    let bounds = &problem.bounds;
    let mut points = Array2::zeros((count, bounds.dimension()));
    let combined = if reference.len() >= 2 { count / 2 } else { 0 };
    for (i, mut row) in points.rows_mut().into_iter().enumerate() {
        if i < given {
            row.assign(&problem.initial_design.row(i));
        } else if i < given + combined {
            let left = rng.random_range(0..reference.len());
            let right = rng.random_range(0..reference.len() - 1);
            let a = &reference[left].point;
            let b = &reference[right + usize::from(right >= left)].point;
            let factor = rng.random_range(-0.5..1.5);
            for (j, x) in row.iter_mut().enumerate() {
                *x = (a[j] + factor * (b[j] - a[j])).clamp(bounds.lower()[j], bounds.upper()[j]);
            }
        } else {
            for (j, x) in row.iter_mut().enumerate() {
                let (lo, hi) = (bounds.lower()[j], bounds.upper()[j]);
                *x = (lo + rng.random::<f64>() * (hi - lo)).clamp(lo, hi);
            }
        }
    }
    points
}

/// Start local solves at selected samples in a continuous finite box.
///
/// The first batch includes every initial design. A short budget admits a prefix
/// of the samples. A local solver must accept the chosen starts, which may be
/// infeasible. Progress receives each completed batch before the next draw.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, initial rows or local
/// solver settings. Callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_core::Result;
/// use designopt_point::{PointBounds, multistart::{multistart, MultistartOptions}, workflow::PointProblem};
/// use ndarray::{ArrayView1, array};
///
/// fn main() -> Result<()> {
///     let mut objective = |x: ArrayView1<'_,f64>| Ok((x[0].powi(2) - 1.0).powi(2));
///     let bounds = PointBounds::new(array![-2.0], array![2.0])?;
///     let mut problem = PointProblem::new(&mut objective, bounds, array![-0.8].view());
///     problem.initial_design = array![[-0.8], [0.8]];
///     let options = MultistartOptions { batch_size: 2, max_iterations: 1, ..Default::default() };
///     let result = multistart(&mut problem, &options, None)?;
///     assert_eq!(result.candidates().len(), 2);
///     assert!(!result.success);
///     Ok(())
/// }
/// ```
pub fn multistart(
    problem: &mut PointProblem<'_, '_>,
    options: &MultistartOptions,
    mut progress: Option<&mut MultistartProgressCallback<'_>>,
) -> Result<MultistartResult> {
    let started = Instant::now();
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "multistart requires continuous variables".into(),
        ));
    }
    let widths = problem.bounds.lengths();
    if widths.iter().any(|side| !side.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "multistart requires finite bounds and widths".into(),
        ));
    }
    let supplied = problem.initial_design.nrows();
    if supplied > options.batch_size
        || problem.initial_design.ncols() != widths.len()
        || problem
            .initial_design
            .rows()
            .into_iter()
            .any(|point| !problem.bounds.contains(point))
    {
        return Err(DesignOptError::InvalidInput(
            "initial_design must fit the bounds and batch_size".into(),
        ));
    }
    options.local_solver.check(problem, 1)?;
    let local_cap = local_row_cap(&options.local_solver)?;
    let cap = problem
        .evaluation_budget
        .total
        .unwrap_or(usize::MAX)
        .min(options.max_evaluations);
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(cap) });
    let cost = 1 + usize::from(problem.constraints.is_some());
    let remaining = || ledger.remaining().expect("finite multistart cap");
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    let initial_rng_state = rng.clone();
    let mut initial_point = if supplied > 0 {
        problem.initial_design.row(0).to_owned()
    } else {
        problem.bounds.lower().clone()
    };
    let mut initial_objective_value = None;
    let mut best = None;
    let mut scatter = Scatter::new(&widths);
    let mut archive = Vec::new();
    let mut history = VecDeque::new();
    let mut runs = Vec::new();
    let mut ranked = Vec::new();
    let mut uniform_runs = Vec::new();
    let mut uniform_draws = 0;
    let mut n_iterations = 0;
    let mut status = OptimizationStatus::MaxIterations;
    let mut nested = EvaluationCounts::default();
    let counts = |nested: EvaluationCounts| EvaluationCounts {
        gradient: nested.gradient,
        hessian: nested.hessian,
        hessian_vector_products: nested.hessian_vector_products,
        subproblems: nested.subproblems,
        ..ledger.counts()
    };

    'batches: for iteration in 1..=options.max_iterations {
        let count = options.batch_size.min(remaining() / cost);
        if count == 0 {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let given = if iteration == 1 {
            supplied.min(count)
        } else {
            0
        };
        let points = draw_batch(problem, &scatter.reference, given, count, &mut rng);
        if options.estimate_unseen {
            uniform_draws += count - given;
        }
        let (values, samples) = observe(problem, options, &ledger, points.view(), &mut best)?;
        if iteration == 1 {
            initial_point = points.row(0).to_owned();
            initial_objective_value = Some(values[0]);
        }
        if count < options.batch_size {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }

        let mut radius = None;
        let trials = match options.start_selection {
            StartSelection::All => samples,
            StartSelection::Mlsl => {
                let distance = critical_distance(&widths, iteration * count, options.sigma)?;
                radius = Some(distance);
                linkage_starts(&mut archive, samples, distance)
            }
            StartSelection::ScatterSearch => {
                let trials: Vec<_> = samples
                    .into_iter()
                    .filter(|s| s.merit.is_finite())
                    .collect();
                scatter.update_reference(&trials, count.isqrt().max(2));
                if iteration == 1 {
                    scatter.reference.first().cloned().into_iter().collect()
                } else {
                    trials
                }
            }
        };
        let before = runs.len();
        for trial in trials {
            if options.start_selection == StartSelection::ScatterSearch
                && !scatter.accepts(&trial, options)
            {
                continue;
            }
            if remaining() < 2 * cost {
                status = OptimizationStatus::MaxEvaluations;
                break 'batches;
            }

            // Hold one complete observation so the local solver cannot spend its rows.
            let reserved = ledger.reserve(1, cost - 1).expect("one endpoint fits");
            let allowance = remaining();
            let index = runs.len();
            runs.push(run_local(
                problem,
                trial.point.view(),
                &options.local_solver,
                &ledger,
            )?);
            drop(reserved);
            let run = &runs[index];
            nested.gradient += run.counts.gradient;
            nested.hessian += run.counts.hessian;
            nested.hessian_vector_products += run.counts.hessian_vector_products;
            nested.subproblems += 1 + run.counts.subproblems;
            let local = &run.result;
            if local.objective_value.is_none() && local.status == OptimizationStatus::MaxEvaluations
            {
                if local_cap.is_some_and(|limit| limit < allowance) {
                    continue;
                }
                status = OptimizationStatus::MaxEvaluations;
                break 'batches;
            }
            if !local.objective_value.is_some_and(f64::is_finite)
                || !problem.bounds.contains(local.point.view())
            {
                continue;
            }

            // The local merit can differ from the policy for the outer comparison.
            let (_, endpoint) = observe(
                problem,
                options,
                &ledger,
                local.point.view().insert_axis(Axis(0)),
                &mut best,
            )?;
            let Some(sample) = endpoint.first() else {
                continue;
            };
            ranked.push((index, sample.rank));
            if sample.feasible {
                if options.start_selection == StartSelection::ScatterSearch {
                    scatter.add_basin(run, options.candidate_tolerance);
                }
                if options.estimate_unseen
                    && trial.row >= given
                    && local.feasible == Some(true)
                    && matches!(
                        local.status,
                        OptimizationStatus::Converged | OptimizationStatus::Optimal
                    )
                {
                    uniform_runs.push(index);
                }
            }
        }
        n_iterations = iteration;
        if options.retain_history || progress.is_some() {
            let accepted = best.as_ref().expect("completed batch has an observation");
            let starts = Array2::from_shape_fn((runs.len() - before, widths.len()), |(i, j)| {
                runs[before + i].start[j]
            });
            let record = MultistartIteration {
                iteration,
                point: accepted.witness.point.clone(),
                objective_value: accepted.rank.1,
                evaluation: accepted.evaluation.clone(),
                samples: points,
                sample_objectives: values,
                starts,
                critical_distance: radius,
                merit_threshold: scatter.threshold,
                counts: counts(nested),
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
        if remaining() == 0 {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
    }

    if status == OptimizationStatus::MaxIterations
        && best.as_ref().is_some_and(|b| !b.rank.1.is_finite())
    {
        status = OptimizationStatus::NoFiniteCandidate;
    }
    let estimated_unseen_minima = if options.estimate_unseen && uniform_runs.len() == uniform_draws
    {
        let w = distinct(&runs, uniform_runs, options.candidate_tolerance).len();
        (uniform_draws > w + 2).then(|| w as f64 * (w + 1) as f64 / (uniform_draws - w - 2) as f64)
    } else {
        None
    };
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).expect("finite endpoint ranks"));
    let candidate_indices = distinct(
        &runs,
        ranked.into_iter().map(|(index, _)| index),
        options.candidate_tolerance,
    );
    let evidence = best
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |b| {
            QualificationEvidence::Known(b.witness.feasible)
        });
    let qualified = qualify_result(status, false, evidence, ledger.exhausted());
    let message = match qualified.status {
        OptimizationStatus::MaxIterations => "Reached the batch limit.",
        OptimizationStatus::MaxEvaluations => "The evaluation budget stopped the search.",
        OptimizationStatus::Stopped => "The progress callback requested termination.",
        OptimizationStatus::NoFiniteCandidate => "No sample had a finite outer merit.",
        _ => unreachable!("multistart cannot certify optimality"),
    };
    Ok(MultistartResult {
        point: best
            .as_ref()
            .map_or_else(|| initial_point.clone(), |b| b.witness.point.clone()),
        objective_value: best.as_ref().and_then(|b| b.witness.objective_value),
        constraint_violation: best.as_ref().and_then(|b| b.witness.constraint_violation),
        final_constraints: best.and_then(|b| b.constraints),
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message: message.into(),
        n_iterations,
        counts: counts(nested),
        initial_point,
        initial_objective_value,
        initial_rng_state,
        history: history.into(),
        local_runs: runs,
        candidate_indices,
        estimated_unseen_minima,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}
