//! Successive halving and Hyperband for a multi-fidelity objective.
//!
//! A bracket starts with independent uniform draws from the finite design box.
//! Each rung evaluates all remaining designs at the same resource. Of `n` designs,
//! the best `floor(n / eta)` advance to the next rung at `eta` times the resource.
//! Ties keep input order. Each promotion costs the full new resource.
//! This rule follows Karnin, Koren and Somekh (2013) and Jamieson and Talwalkar (2016).
//! It can discard the best design if cheap evaluations predict the final ranking poorly.
//!
//! Hyperband (Li et al., 2017) varies the balance between sample size and initial resource.
//! For maximum resource `R` and minimum `m`, the deepest bracket has
//! `s_max = floor(log_eta(R / m))` promotions. For each `s` from `s_max` down to zero,
//! Hyperband starts `ceil((s_max + 1) eta^s / (s + 1))` designs at `R / eta^s`.
//! Before rounding, each bracket spends `(s_max + 1) R`. The last bracket evaluates
//! fresh designs directly at `R`. A finite schedule cannot prove global optimality.
//!
//! # Example
//!
//! ```
//! use designopt_point::{MultiFidelityProblem, PointBounds};
//! use designopt_point::successive_halving::{
//!     SuccessiveHalvingBrackets, SuccessiveHalvingOptions, successive_halving,
//! };
//! use ndarray::{ArrayView2, array};
//!
//! let mut objective = |x: ArrayView2<'_, f64>, resource: f64| {
//!     Ok(x.column(0).mapv(|v| (v - 1. / resource).powi(2)))
//! };
//! let bounds = PointBounds::new(array![0.], array![1.])?;
//! let mut problem = MultiFidelityProblem::new(
//!     &mut objective, bounds, 1., 9., Default::default(), None,
//! )?;
//! let options = SuccessiveHalvingOptions {
//!     brackets: SuccessiveHalvingBrackets::Single,
//!     ..Default::default()
//! };
//! let result = successive_halving(&mut problem, &options, None)?;
//! let schedule: Vec<_> = result.rungs.iter().map(|r| (r.designs.nrows(), r.resource)).collect();
//! assert_eq!(schedule, [(9, 1.), (3, 3.), (1, 9.)]);
//! assert_eq!((result.counts.objective, result.counts.resource), (13, 27.));
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, Axis};
use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::ToPrimitive;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

use crate::multi_fidelity::MultiFidelityEvaluator;
use crate::results::retain_record;
use crate::{
    MultiFidelityCounts, MultiFidelityProblem, ObservationWitness, OptimizationStatus, PointBounds,
    QualificationEvidence, qualify_result,
};

/// Selection of brackets for [`successive_halving`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SuccessiveHalvingBrackets {
    /// Run only the deepest bracket. This costs less but relies more on early rankings.
    Single,
    /// Run every bracket from the deepest to a fresh sample at the maximum resource.
    #[default]
    Hyperband,
}

impl SuccessiveHalvingBrackets {
    /// Choices in declaration order.
    pub const ALL: [Self; 2] = [Self::Single, Self::Hyperband];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Hyperband => "hyperband",
        }
    }

    /// Parse a shared name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::choice_deserialize!(SuccessiveHalvingBrackets);

/// Bracket selection, limits and diagnostics for [`successive_halving`].
#[derive(Clone, Debug)]
pub struct SuccessiveHalvingOptions {
    /// Brackets to evaluate. Defaults to Hyperband.
    pub brackets: SuccessiveHalvingBrackets,
    /// Resource multiplier `eta`, at least 2. Larger values eliminate more designs. Defaults to 3.
    pub reduction_factor: usize,
    /// Positive sample size for a single bracket. The default `None` uses `eta^s_max`.
    /// A smaller sample shortens the bracket to keep at least one finalist.
    /// Hyperband sets its own sample sizes and requires `None`.
    pub n_designs: Option<usize>,
    /// Cap on completed rungs across brackets. The default `None` allows all rungs.
    pub max_iterations: Option<usize>,
    /// Additional row cap. Defaults to 100,000. Use `None` to apply only the problem budgets.
    pub max_evaluations: Option<usize>,
    /// Seed for the uniform draws. Defaults to 0.
    pub seed: u64,
    /// Positive spacing of history records. The first and latest also stay. Defaults to 1.
    pub history_stride: usize,
    /// Positive cap on recent history records. Defaults to `None` for no cap.
    pub history_limit: Option<usize>,
}

impl Default for SuccessiveHalvingOptions {
    fn default() -> Self {
        Self {
            brackets: SuccessiveHalvingBrackets::Hyperband,
            reduction_factor: 3,
            n_designs: None,
            max_iterations: None,
            max_evaluations: Some(100_000),
            seed: 0,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl SuccessiveHalvingOptions {
    /// Check the schedule and limits before drawing a sample.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for an invalid field or a sample size with Hyperband.
    pub fn validate(&self) -> Result<()> {
        for (valid, message) in [
            (
                self.reduction_factor >= 2,
                "reduction_factor must be at least 2",
            ),
            (self.n_designs != Some(0), "n_designs must be positive"),
            (
                self.brackets != SuccessiveHalvingBrackets::Hyperband || self.n_designs.is_none(),
                "n_designs must be None for Hyperband",
            ),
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
        Ok(())
    }
}

/// Observations at one resource in one bracket.
#[derive(Clone, Debug, Serialize)]
pub struct SuccessiveHalvingIteration {
    /// One-based number across brackets, including any partial final rung.
    pub iteration: usize,
    /// Number of planned promotions in this bracket.
    pub bracket: usize,
    /// Zero-based index within the bracket.
    pub rung: usize,
    /// Resource charged per row.
    pub resource: f64,
    /// Requested rows before budget limits. Serialization uses a decimal string above `u64::MAX`.
    #[serde(serialize_with = "serialize_size")]
    pub planned_size: BigUint,
    /// Evaluated designs in callback order, one row per design.
    pub designs: Array2<f64>,
    /// Objective values in the same order as the designs.
    pub values: Array1<f64>,
    /// Best design on this rung alone.
    pub point: Array1<f64>,
    /// Objective at [`Self::point`] on this rung.
    pub objective_value: f64,
    /// Cumulative work through these observations.
    pub counts: MultiFidelityCounts,
    /// Seconds since the solver began.
    pub elapsed_seconds: f64,
}

fn serialize_size<S: serde::Serializer>(
    size: &BigUint,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    match size.to_u64() {
        Some(n) => serializer.serialize_u64(n),
        None => serializer.collect_str(size),
    }
}

/// Observe each completed rung and return true to stop.
pub type SuccessiveHalvingProgressCallback<'a> =
    dyn FnMut(&SuccessiveHalvingIteration) -> bool + 'a;

/// Best design at the highest observed resource and the full record of observations.
#[derive(Clone, Debug, Serialize)]
pub struct SuccessiveHalvingResult {
    /// Best design at the highest resource used, or the box midpoint if no rows ran.
    pub point: Array1<f64>,
    /// Value at the maximum resource, or `None` until a row reaches it.
    pub objective_value: Option<f64>,
    /// Best design on the first rung, or the box midpoint if no rows ran.
    pub initial_point: Array1<f64>,
    /// First rung's best value, present only if that rung used the maximum resource.
    pub initial_objective_value: Option<f64>,
    /// Completion below all limits gives [`OptimizationStatus::EvaluationsCompleted`].
    /// Exact ties count as limits. A callback stop takes priority over all limits.
    /// A row or resource limit gives [`OptimizationStatus::MaxEvaluations`] even at the rung limit.
    pub status: OptimizationStatus,
    /// Reason for termination before qualification.
    pub solver_status: OptimizationStatus,
    /// Always false. Schedule completion gives no convergence evidence.
    pub success: bool,
    /// Whether a row, resource or rung limit stopped the search.
    pub budget_exhausted: bool,
    /// Box feasibility of the selected observation, absent if no rows ran.
    pub feasible: Option<bool>,
    /// Zero for a box observation, absent if no rows ran.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Completed rungs before history thinning.
    pub n_iterations: usize,
    /// Total work, including any partial rung.
    pub counts: MultiFidelityCounts,
    /// Seconds spent in the search, including model calls and progress callbacks.
    pub elapsed_seconds: f64,
    /// All nonempty rungs, including a partial last rung when a budget cut it short.
    pub rungs: Vec<SuccessiveHalvingIteration>,
    /// Completed rungs after history thinning.
    pub history: Vec<SuccessiveHalvingIteration>,
    /// Generator before the first draw, absent when no rows ran.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

// Exact division avoids overflow and logarithm roundoff at powers of eta.
fn bracket_depth(minimum: f64, maximum: &BigRational, options: &SuccessiveHalvingOptions) -> usize {
    let minimum = BigRational::from_float(minimum).expect("finite minimum resource");
    let mut ratio = (maximum / minimum).to_integer();
    if let Some(size) = options.n_designs {
        ratio = ratio.min(size.into());
    }
    let eta = BigInt::from(options.reduction_factor);
    let mut depth = 0;
    while ratio >= eta {
        ratio /= &eta;
        depth += 1;
    }
    depth
}

fn sample(bounds: &PointBounds, size: usize, rng: &mut ChaCha8Rng) -> Result<Array2<f64>> {
    let mut coordinates = Vec::new();
    coordinates
        .try_reserve_exact(size.saturating_mul(bounds.dimension()))
        .map_err(|_| {
            DesignOptError::InvalidInput(
                "rung is too large to allocate. Set max_evaluations".into(),
            )
        })?;
    // The width can overflow even with finite endpoints.
    for _ in 0..size {
        for (&lo, &hi) in bounds.lower().iter().zip(bounds.upper()) {
            let weight = rng.random::<f64>();
            coordinates.push(((1. - weight) * lo + weight * hi).clamp(lo, hi));
        }
    }
    Ok(Array2::from_shape_vec((size, bounds.dimension()), coordinates).expect("one row per draw"))
}

fn promote(previous: &SuccessiveHalvingIteration, size: usize) -> Array2<f64> {
    let mut rank: Vec<_> = (0..previous.values.len()).collect();
    // Stable ordering also keeps signed zeros in their original order.
    rank.sort_by(|&a, &b| {
        previous.values[a]
            .partial_cmp(&previous.values[b])
            .expect("finite values")
    });
    previous.designs.select(Axis(0), &rank[..size])
}

/// Minimize a multi-fidelity objective by promoting promising designs.
///
/// Each objective call receives the affordable prefix of one rung.
/// A promotion incurs the full resource charge again. The optional progress
/// callback receives only completed rungs. The result retains every observation.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for invalid options, a sample too large
/// to allocate or an invalid objective output. Propagates objective errors.
pub fn successive_halving(
    problem: &mut MultiFidelityProblem<'_>,
    options: &SuccessiveHalvingOptions,
    mut progress: Option<&mut SuccessiveHalvingProgressCallback<'_>>,
) -> Result<SuccessiveHalvingResult> {
    let started = Instant::now();
    options.validate()?;
    let target = problem.max_resource();
    let maximum = BigRational::from_float(target).expect("finite maximum resource");
    let depth = bracket_depth(problem.min_resource(), &maximum, options);
    let eta = options.reduction_factor;
    let mut evaluator = MultiFidelityEvaluator::new(problem, options.max_evaluations);
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    let mut initial_rng_state = None;
    let mut rungs = Vec::new();
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut stopped = false;
    let mut interrupted = false;

    'schedule: for bracket in (0..=depth).rev() {
        let mut scale = BigUint::from(eta).pow(bracket as u32);
        let mut planned = match options.n_designs {
            Some(size) => BigUint::from(size),
            None => (&scale * (depth + 1) + bracket) / (bracket + 1),
        };
        for rung in 0..=bracket {
            if options.max_iterations == Some(completed) {
                break 'schedule;
            }
            // Round each resource once. Repeated multiplication can miss the target.
            let resource = (&maximum / BigInt::from(scale.clone()))
                .to_f64()
                .expect("resource between finite endpoints");
            let requested = planned.to_usize();
            let size = evaluator.affordable_rows(requested.unwrap_or(usize::MAX), resource)?;
            interrupted = requested != Some(size);
            if size == 0 {
                break 'schedule;
            }
            let designs = if rung == 0 {
                if rungs.is_empty() {
                    initial_rng_state = Some(rng.clone());
                }
                sample(evaluator.problem.design_bounds(), size, &mut rng)?
            } else {
                promote(rungs.last().expect("previous rung"), size)
            };
            let values = evaluator.objective(designs.view(), resource)?;
            let best = (0..size)
                .min_by(|&a, &b| values[a].partial_cmp(&values[b]).expect("finite values"))
                .expect("nonempty rung");
            rungs.push(SuccessiveHalvingIteration {
                iteration: completed + 1,
                bracket,
                rung,
                resource,
                planned_size: planned.clone(),
                point: designs.row(best).to_owned(),
                objective_value: values[best],
                designs,
                values,
                counts: evaluator.counts(),
                elapsed_seconds: started.elapsed().as_secs_f64(),
            });
            if interrupted {
                break 'schedule;
            }
            completed += 1;
            retain_record(
                &mut history,
                completed,
                options.history_stride,
                options.history_limit,
                |&i| i,
            );
            if progress
                .as_mut()
                .is_some_and(|callback| callback(&rungs[completed - 1]))
            {
                stopped = true;
                break 'schedule;
            }
            planned /= eta;
            scale /= eta;
        }
        if options.brackets == SuccessiveHalvingBrackets::Single {
            break;
        }
    }

    let (status, message) = if stopped {
        (
            OptimizationStatus::Stopped,
            "The callback stopped the search.",
        )
    } else if evaluator.row_limit_reached() {
        (
            OptimizationStatus::MaxEvaluations,
            "The search reached the objective row limit.",
        )
    } else if interrupted || evaluator.resource_limit_reached() {
        (
            OptimizationStatus::MaxEvaluations,
            "The resource budget ended the search.",
        )
    } else if options.max_iterations == Some(completed) {
        (
            OptimizationStatus::MaxIterations,
            "The search reached the rung limit.",
        )
    } else {
        (
            OptimizationStatus::EvaluationsCompleted,
            "The bracket schedule finished.",
        )
    };

    // Values are comparable only at the same resource. A partial rung can still win.
    let winner = rungs.iter().reduce(|best, candidate| {
        if candidate.resource > best.resource
            || (candidate.resource == best.resource
                && candidate.objective_value < best.objective_value)
        {
            candidate
        } else {
            best
        }
    });
    let bounds = evaluator.problem.design_bounds();
    let initial_point = match rungs.first() {
        Some(first) => first.point.clone(),
        None => Array1::from_iter(
            bounds
                .lower()
                .iter()
                .zip(bounds.upper())
                .map(|(&lo, &hi)| (lo / 2. + hi / 2.).clamp(lo, hi)),
        ),
    };
    let initial_objective_value = rungs
        .first()
        .filter(|r| r.resource == target)
        .map(|r| r.objective_value);
    let point = winner.map_or_else(|| initial_point.clone(), |r| r.point.clone());
    let objective_value = winner
        .filter(|r| r.resource == target)
        .map(|r| r.objective_value);
    let observed = winner.is_some();
    let witness = ObservationWitness::new(point, objective_value, true, observed.then_some(0.))?;
    // A zero rung limit leaves a known in-box midpoint without an observation.
    let qualified = qualify_result(
        status,
        false,
        QualificationEvidence::Known(witness.feasible),
        status == OptimizationStatus::MaxEvaluations,
    );
    let history = history.into_iter().map(|i| rungs[i - 1].clone()).collect();
    Ok(SuccessiveHalvingResult {
        point: witness.point,
        objective_value: witness.objective_value,
        initial_point,
        initial_objective_value,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        budget_exhausted: matches!(
            qualified.status,
            OptimizationStatus::MaxIterations | OptimizationStatus::MaxEvaluations
        ),
        feasible: if observed { qualified.feasible } else { None },
        constraint_violation: witness.constraint_violation,
        message: message.into(),
        n_iterations: completed,
        counts: evaluator.counts(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        rungs,
        history,
        initial_rng_state,
    })
}
