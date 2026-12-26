//! Stochastic radial basis optimization of an expensive scalar merit in a finite box.
//!
//! The method of Regis and Shoemaker (2007) balances predicted improvement against
//! exploration. Each iteration fits a cubic radial basis function with an affine
//! tail. The fit assumes a deterministic response. It uses the first finite merit
//! at each distinct design after scaling free coordinates by their bound widths.
//! Scaling removes the effect of physical units on distances. Constraints enter
//! through the evaluation merit.
//!
//! Uniform samples explore the box. Gaussian steps from the best observation
//! search nearby and stop at the bounds. Dynamic coordinate search (DYCORS,
//! Regis and Shoemaker, 2013) reduces the probability of perturbing each free
//! coordinate as observations accumulate. This limits the size of local moves
//! in high dimensions.
//!
//! Each candidate receives a weighted sum of its predicted merit and its negative
//! distance to the nearest training design. Each term scales to the unit interval
//! over the candidate set. Cycling the weight varies the emphasis on exploration.
//! Only the lowest scoring candidate needs an observation. A singular fit or
//! nonfinite prediction leaves distance as the only guide. Leave-one-out errors
//! measure how well the model predicts omitted observations. They cannot certify
//! an optimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::f64::consts::TAU;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, Axis};
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::radial_basis::fit_radial_basis;
use crate::results::retain_record;
use crate::sequential_model::{
    SequentialModelResult, SequentialSearch, validate_batch, validate_evaluation,
};
use crate::workflow::PointProblem;
use crate::{EvaluationCounts, EvaluationOptions, OptimizationStatus};

/// Selection of free coordinates for Gaussian steps. Both policies also draw uniform samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RadialBasisCandidates {
    /// Perturb every free coordinate.
    #[default]
    GlobalLocal,
    /// Perturb a random subset by dynamic coordinate search.
    Dycors,
}

impl RadialBasisCandidates {
    /// Candidate policies in declaration order.
    pub const ALL: [Self; 2] = [Self::GlobalLocal, Self::Dycors];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GlobalLocal => "global-local",
            Self::Dycors => "dycors",
        }
    }

    /// Parse a shared name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|policy| designopt_core::choice_names::choice_name_matches(name, policy.as_str()))
    }
}
designopt_core::assert_choice_names!(RadialBasisCandidates);

/// Controls for [`radial_basis_optimization`].
#[derive(Clone, Debug)]
pub struct RadialBasisOptions {
    /// Candidate policy. Defaults to [`RadialBasisCandidates::GlobalLocal`].
    pub candidates: RadialBasisCandidates,
    /// Positive size of the starting batch, at least the number of supplied designs.
    /// Defaults to 10. Supplied designs come first. The affine tail needs more
    /// distinct designs than free coordinates.
    pub initial_evaluations: usize,
    /// Candidates per trial, at least 2. Defaults to 256. Half, rounded down, use Gaussian steps.
    /// A smaller set costs less to score but can miss a good trial.
    pub candidate_count: usize,
    /// Gaussian standard deviation in fractions of the bound width, in `(0, 1]`. Defaults to 0.2.
    pub perturbation_scale: f64,
    /// Maximum trials after initialization. Defaults to 100. Zero evaluates only the starting batch.
    pub max_iterations: usize,
    /// Total objective and nonlinear constraint rows. Defaults to 100. Zero denies all rows.
    pub max_evaluations: usize,
    /// Seed for the initial sample and candidate draws. Defaults to 0.
    pub seed: u64,
    /// Constraint terms for a scalar objective. The default merit ignores constraints.
    /// Custom scalarizers are unsupported.
    pub evaluation: EvaluationOptions,
    /// Keep selected trial records. Defaults to true. Progress callbacks receive every trial.
    pub retain_history: bool,
    /// Positive spacing of retained trials. The first and latest also stay. Defaults to 1.
    pub history_stride: usize,
    /// Positive cap on recent records. Defaults to `None` for no cap.
    pub history_limit: Option<usize>,
}

impl Default for RadialBasisOptions {
    fn default() -> Self {
        Self {
            candidates: RadialBasisCandidates::GlobalLocal,
            initial_evaluations: 10,
            candidate_count: 256,
            perturbation_scale: 0.2,
            max_iterations: 100,
            max_evaluations: 100,
            seed: 0,
            evaluation: EvaluationOptions::default(),
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl RadialBasisOptions {
    /// Check the search and evaluation controls before sampling.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its domain.
    pub fn validate(&self) -> Result<()> {
        for (valid, message) in [
            (
                self.initial_evaluations > 0,
                "initial_evaluations must be positive",
            ),
            (
                self.candidate_count >= 2,
                "candidate_count must be at least 2",
            ),
            (
                self.perturbation_scale > 0.0 && self.perturbation_scale <= 1.0,
                "perturbation_scale must lie in (0, 1]",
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
        validate_batch("candidate_count", self.candidate_count, 1)?;
        validate_evaluation(&self.evaluation)
    }
}

/// One evaluated trial and the evidence used to choose it.
#[derive(Clone, Debug, Serialize)]
pub struct RadialBasisIteration {
    /// One-based trial number after initialization.
    pub iteration: usize,
    /// Best observed design so far, in physical coordinates.
    pub point: Array1<f64>,
    /// Merit of the best design.
    pub objective_value: f64,
    /// Evaluated design, one entry per coordinate.
    pub trial_point: Array1<f64>,
    /// Observed merit of the trial.
    pub trial_value: f64,
    /// Signed leave-one-out errors for distinct finite training designs before this trial,
    /// in observation order. Each error is observed merit minus the prediction without that
    /// design. Positive infinity marks an unavailable prediction.
    pub loo_errors: Array1<f64>,
    /// Weight of the scaled prediction. Cycles through 0.3, 0.5, 0.8 and 0.95.
    /// Zero indicates distance-only exploration.
    pub prediction_weight: f64,
    /// Probability of selecting a free coordinate for a Gaussian step.
    /// An empty selection adds one random coordinate when any are free.
    pub perturbation_probability: f64,
    /// Cumulative work through this trial.
    pub counts: EvaluationCounts,
    /// Seconds since initialization began.
    pub elapsed_seconds: f64,
}

/// Receive each completed trial. Return true to stop.
pub type RadialBasisProgressCallback<'a> = dyn FnMut(&RadialBasisIteration) -> bool + 'a;

/// Scale finite scores without overflowing a difference of opposite signs.
fn scale(mut values: Array1<f64>) -> Array1<f64> {
    let low = values.fold(f64::INFINITY, |x, &y| x.min(y));
    let high = values.fold(f64::NEG_INFINITY, |x, &y| x.max(y));
    if low == high {
        values.fill(0.0);
    } else if (high - low).is_finite() {
        values.mapv_inplace(|x| (x - low) / (high - low));
    } else {
        values.mapv_inplace(|x| (x / 2.0 - low / 2.0) / (high / 2.0 - low / 2.0));
    }
    values
}

/// Draw in physical coordinates so that unselected coordinates remain exactly unchanged.
fn candidates(
    best: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    probability: f64,
    options: &RadialBasisOptions,
    rng: &mut impl Rng,
) -> Array2<f64> {
    let uniform = options.candidate_count - options.candidate_count / 2;
    let mut pool = Array2::zeros((options.candidate_count, best.len()));
    let mut selected = Vec::with_capacity(best.len());
    for (i, mut row) in pool.rows_mut().into_iter().enumerate() {
        if i < uniform {
            for j in 0..best.len() {
                let x = lower[j] + rng.random::<f64>() * (upper[j] - lower[j]);
                row[j] = x.clamp(lower[j], upper[j]);
            }
            continue;
        }
        row.assign(best);
        selected.clear();
        selected.extend(
            (0..best.len()).filter(|_| probability == 1.0 || rng.random::<f64>() < probability),
        );
        if selected.is_empty() && !best.is_empty() {
            selected.push(rng.random_range(0..best.len()));
        }
        for &j in &selected {
            // The Box-Muller transform gives a standard Gaussian draw.
            let radius = (-2.0 * (-rng.random::<f64>()).ln_1p()).sqrt();
            let gaussian = radius * (TAU * rng.random::<f64>()).cos();
            let step = options.perturbation_scale * gaussian * (upper[j] - lower[j]);
            row[j] = (best[j] + step).clamp(lower[j], upper[j]);
        }
    }
    pool
}

/// Minimize a deterministic scalar merit in a continuous box with finite widths.
///
/// The search needs a finite initial merit to start. The result keeps the best
/// observation at a budget limit or a callback stop.
///
/// # Errors
///
/// Returns an error for invalid controls, bounds, integer variables or starting designs.
/// Evaluation errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::radial_basis_optimization::{
///     RadialBasisCandidates, RadialBasisOptions, radial_basis_optimization,
/// };
/// use designopt_point::workflow::PointProblem;
/// use designopt_point::PointBounds;
/// use ndarray::{ArrayView1, array};
///
/// let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2));
/// let bounds = PointBounds::new(array![0.0], array![1.0])?;
/// let mut problem = PointProblem::new(&mut objective, bounds, array![0.8].view());
/// let options = RadialBasisOptions {
///     candidates: RadialBasisCandidates::Dycors,
///     max_evaluations: 24,
///     seed: 3,
///     ..Default::default()
/// };
/// let result = radial_basis_optimization(&mut problem, &options, None)?;
/// assert!((result.point[0] - 0.3).abs() < 0.01);
/// assert_eq!(result.counts.objective, 24);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn radial_basis_optimization(
    problem: &mut PointProblem<'_, '_>,
    options: &RadialBasisOptions,
    mut progress: Option<&mut RadialBasisProgressCallback<'_>>,
) -> Result<SequentialModelResult<RadialBasisIteration>> {
    options.validate()?;
    validate_batch(
        "candidate_count",
        options.candidate_count,
        problem.bounds.dimension(),
    )?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "radial_basis_optimization requires empty integer_variables".into(),
        ));
    }
    let mut search = SequentialSearch::new(
        problem,
        options.initial_evaluations,
        options.max_evaluations,
        options.seed,
        &options.evaluation,
    )?;
    let free: Vec<_> = (0..search.bounds.dimension())
        .filter(|&j| search.bounds.upper()[j] > search.bounds.lower()[j])
        .collect();
    let lower = search.bounds.lower().select(Axis(0), &free);
    let upper = search.bounds.upper().select(Axis(0), &free);
    let widths = &upper - &lower;
    let trials = search.remaining.min(options.max_iterations);
    let weights = [0.3, 0.5, 0.8, 0.95];
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut model_fits = 0;
    let mut acquisition_rows = 0;

    for iteration in 1..=options.max_iterations {
        if search.status.is_some() {
            break;
        }
        // Distinct physical designs can coincide after scaling at working precision.
        let scaled = (search.points.select(Axis(1), &free) - &lower) / &widths;
        let mut first = Vec::new();
        for i in 0..scaled.nrows() {
            if !first.iter().any(|&j| scaled.row(j) == scaled.row(i)) {
                first.push(i);
            }
        }
        let centers = scaled.select(Axis(0), &first);
        let model = if free.is_empty() {
            None
        } else {
            model_fits += 1;
            fit_radial_basis(centers.view(), search.values.select(Axis(0), &first).view())
        };

        // Each trial spends one observation. DYCORS decays logarithmically over
        // the affordable trials, including any tighter limit on the problem.
        let mut probability = if free.is_empty() { 0.0 } else { 1.0 };
        if options.candidates == RadialBasisCandidates::Dycors && !free.is_empty() {
            probability = (20.0 / free.len() as f64).min(1.0);
            if trials > 1 {
                probability *= 1.0 - (iteration as f64).ln() / (trials as f64).ln();
            }
        }
        let pool = candidates(
            &search.point.select(Axis(0), &free),
            &lower,
            &upper,
            probability,
            options,
            &mut search.rng,
        );
        let queries = (&pool - &lower) / &widths;
        acquisition_rows += queries.nrows();
        let distances = Array1::from_shape_fn(queries.nrows(), |i| {
            (0..centers.nrows())
                .map(|j| {
                    queries
                        .row(i)
                        .iter()
                        .zip(centers.row(j))
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        });
        let mut score = scale(-&distances);
        let mut weight = 0.0;
        if let Some(model) = &model {
            let predictions = model.predict(queries.view());
            if predictions.iter().all(|x| x.is_finite()) {
                weight = weights[(iteration - 1) % weights.len()];
                score = weight * scale(predictions) + (1.0 - weight) * score;
            }
        }
        // A clipped step can coincide with a previous observation at a bound.
        let new_design = distances.iter().any(|&distance| distance > 0.0);
        let chosen = (0..score.len())
            .filter(|&i| !new_design || distances[i] > 0.0)
            .min_by(|&i, &j| score[i].total_cmp(&score[j]))
            .expect("at least one eligible candidate");
        let mut trial = search.point.clone();
        for (k, &j) in free.iter().enumerate() {
            trial[j] = pool[(chosen, k)];
        }
        let observed = search.observe(problem, trial.view())?;
        n_iterations = iteration;
        if options.retain_history || progress.is_some() {
            let record = RadialBasisIteration {
                iteration,
                point: search.point.clone(),
                objective_value: search.value,
                trial_point: trial,
                trial_value: observed,
                loo_errors: model.map_or_else(
                    || Array1::from_elem(centers.nrows(), f64::INFINITY),
                    |m| m.loo_errors,
                ),
                prediction_weight: weight,
                perturbation_probability: probability,
                counts: search.counts(model_fits),
                elapsed_seconds: search.elapsed_seconds(),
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
                search.status = Some(OptimizationStatus::Stopped);
                break;
            }
        }
    }
    search.finish(problem, history, n_iterations, model_fits, acquisition_rows)
}
