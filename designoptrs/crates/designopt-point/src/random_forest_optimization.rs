//! Sequential model-based optimization with a random forest.
//!
//! This method follows Sequential Model-based Algorithm Configuration (SMAC,
//! Hutter, Hoos and Leyton-Brown, 2011) on a bounded numerical design space.
//! The forest models the scalar merit, including any selected constraint terms.
//! The lowest observed merit determines the incumbent. Its measured residuals
//! determine feasibility.
//!
//! Each regression tree fits a bootstrap sample of the finite observations.
//! The mean and variance across trees define an approximate normal distribution
//! for the merit. Expected improvement measures the expected positive decrease
//! from the incumbent under that distribution. Tree disagreement can vanish
//! even in unexplored regions. Periodic uniform draws explore independently
//! of the forest.
//!
//! Tree predictions are constant within each leaf. Local searches therefore
//! compare finite steps from the best distinct observations. Each search probes
//! both directions of a randomly chosen free coordinate. It moves to a higher
//! score or halves the step fraction. The best probe or uniform candidate wins.
//! The model search repeats a finite observation only if all candidates have one.
//! Every proposal respects the box and integer restrictions before scoring.
//! The search gives no optimality certificate.
//!
//! # Examples
//!
//! ```
//! use designopt_point::PointBounds;
//! use designopt_point::random_forest_optimization::{RandomForestOptions, random_forest_optimization};
//! use designopt_point::workflow::PointProblem;
//! use ndarray::{ArrayView1, array};
//!
//! let bounds = PointBounds::new(array![0.], array![2.])?;
//! let mut cost = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.).powi(2));
//! let mut problem = PointProblem::new(&mut cost, bounds, array![0.].view());
//! problem.integer_variables.push(0);
//! problem.initial_design = array![[0.], [2.]];
//! let options = RandomForestOptions {
//!     initial_evaluations: 2,
//!     max_evaluations: 3,
//!     ..Default::default()
//! };
//! let result = random_forest_optimization(&mut problem, &options, None)?;
//! assert_eq!(result.point, array![1.]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashSet, VecDeque};

use designopt_core::{DesignOptError, Result, sample_box};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rand::Rng;

use crate::bayesian::expected_gain;
use crate::regression_forest::{RegressionForest, fit_regression_forest};
use crate::results::retain_record;
use crate::sequential_model::{
    SequentialModelResult, SequentialSearch, validate_batch, validate_evaluation,
};
use crate::workflow::PointProblem;
use crate::{EvaluationCounts, EvaluationOptions, OptimizationStatus};

/// Controls for [`random_forest_optimization`].
#[derive(Clone, Debug)]
pub struct RandomForestOptions {
    /// Positive initial batch size. It must cover all supplied designs. Default `10`.
    /// Uniform draws fill the remaining rows.
    pub initial_evaluations: usize,
    /// Bootstrap trees per fit, at least two. Default `16`.
    /// Fewer trees save fit time but give less stable estimates of disagreement.
    pub n_trees: usize,
    /// Positive uniform pool size per fit. Default `128`.
    /// A smaller pool costs less to score but can miss a promising region.
    pub random_candidates: usize,
    /// Positive limit on distinct local starts per fit. Default `5`.
    /// Fewer starts save probes but explore fewer neighborhoods.
    pub local_starts: usize,
    /// Positive number of probe pairs per start. Default `8`.
    /// Fewer pairs save time but can end a search before it reaches a better leaf.
    pub local_steps: usize,
    /// Draw without a model every such iteration after initialization, at least two. Default `5`.
    pub random_interval: usize,
    /// Trial limit after initialization. Zero runs only the initial batch. Default `100`.
    pub max_iterations: usize,
    /// Combined objective and constraint row limit, including initialization. Default `100`.
    pub max_evaluations: usize,
    /// Scalar merit settings without a vector scalarizer.
    /// [`EvaluationOptions::default`] ignores constraints in the merit.
    pub evaluation: EvaluationOptions,
    /// Seed of the `ChaCha8Rng` stream for sampling and fitting. Default `0`.
    pub seed: u64,
    /// Keep records independently of the progress callback. Default `true`.
    pub retain_history: bool,
    /// Positive record spacing. The first and latest iterations also qualify. Default `1`.
    pub history_stride: usize,
    /// Positive limit on recent retained records. Default `None` keeps all selected records.
    pub history_limit: Option<usize>,
}

impl Default for RandomForestOptions {
    fn default() -> Self {
        Self {
            initial_evaluations: 10,
            n_trees: 16,
            random_candidates: 128,
            local_starts: 5,
            local_steps: 8,
            random_interval: 5,
            max_iterations: 100,
            max_evaluations: 100,
            evaluation: EvaluationOptions::default(),
            seed: 0,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl RandomForestOptions {
    /// Check the forest, search and history controls.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        for (name, value, minimum) in [
            ("initial_evaluations", self.initial_evaluations, 1),
            ("n_trees", self.n_trees, 2),
            ("random_candidates", self.random_candidates, 1),
            ("local_starts", self.local_starts, 1),
            ("local_steps", self.local_steps, 1),
            ("random_interval", self.random_interval, 2),
            ("history_stride", self.history_stride, 1),
            ("history_limit", self.history_limit.unwrap_or(1), 1),
        ] {
            if value < minimum {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be at least {minimum}."
                )));
            }
        }
        if !RegressionForest::fits_tree_count(self.n_trees) {
            return Err(DesignOptError::InvalidInput(
                "n_trees exceeds the addressable forest size".into(),
            ));
        }
        validate_batch("random_candidates", self.random_candidates, 1)?;
        validate_evaluation(&self.evaluation)
    }
}

/// How the solver selected a trial.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RandomForestSource {
    /// A uniform candidate won the model search.
    Pool,
    /// A local probe won the model search.
    Local,
    /// The solver drew a design without fitting a model.
    Random,
}

/// One trial and the incumbent after its evaluation.
#[derive(Clone, Debug, serde::Serialize)]
pub struct RandomForestIteration {
    /// One-based trial number after initialization.
    pub iteration: usize,
    /// Best observed design after this trial.
    pub point: Array1<f64>,
    /// Merit of `point`.
    pub objective_value: f64,
    /// Evaluated design.
    pub trial_point: Array1<f64>,
    /// Observed merit of the trial.
    pub trial_value: f64,
    /// Selection rule for this trial.
    pub source: RandomForestSource,
    /// Mean tree prediction at the trial, absent without a model.
    pub predicted_mean: Option<f64>,
    /// Population standard deviation across trees, absent without a model.
    pub predicted_standard_deviation: Option<f64>,
    /// Expected positive decrease in merit before evaluation, absent without a model.
    pub expected_improvement: Option<f64>,
    /// Rows scored this iteration, including local starts and repeated probes.
    pub acquisition_rows: usize,
    /// Cumulative work through this trial.
    pub counts: EvaluationCounts,
    /// Seconds since initialization began.
    pub elapsed_seconds: f64,
}

/// Observe every completed trial. Return `true` to stop.
pub type RandomForestProgressCallback<'a> = dyn FnMut(&RandomForestIteration) -> bool + 'a;

#[derive(Clone, Copy)]
struct Prediction {
    mean: f64,
    deviation: f64,
    improvement: f64,
}

struct Trial {
    point: Array1<f64>,
    source: RandomForestSource,
    prediction: Option<Prediction>,
    acquisition_rows: usize,
}

/// Compare local probes and uniform candidates under the same fitted forest.
fn maximize_improvement(
    search: &mut SequentialSearch,
    integer_variables: &[usize],
    options: &RandomForestOptions,
) -> Result<Trial> {
    let forest = fit_regression_forest(
        search.points.view(),
        search.values.view(),
        &mut search.rng,
        options.n_trees,
        None,
        1,
    );
    let score = |points: &Array2<f64>| {
        let (means, deviations) = forest.predict_mean_std(points.view());
        means
            .into_iter()
            .zip(deviations)
            .map(|(mean, deviation)| {
                let improvement = expected_gain(search.value, mean, deviation, 0.0);
                Prediction {
                    mean,
                    deviation,
                    improvement,
                }
            })
            .collect::<Vec<_>>()
    };

    // Signed zeros represent the same design. A leaf can tie many observations,
    // so prefer unobserved candidates and keep the first candidate on a tie.
    let key = |row: ArrayView1<'_, f64>| {
        row.iter()
            .map(|&x| if x == 0.0 { 0 } else { x.to_bits() })
            .collect::<Vec<_>>()
    };
    let seen: HashSet<_> = search.points.outer_iter().map(key).collect();
    let mut winner = None;
    let mut best = (false, f64::NEG_INFINITY);
    let mut consider = |point: ArrayView1<'_, f64>, source, prediction: Prediction| {
        let rank = (!seen.contains(&key(point)), prediction.improvement);
        if rank > best {
            best = rank;
            winner = Some((point.to_owned(), source, prediction));
        }
    };

    let bounds = &search.bounds;
    let mut pool = sample_box(bounds, options.random_candidates, &mut search.rng)?;
    for mut row in pool.rows_mut() {
        let point = search.domain.project(row.view(), bounds)?;
        row.assign(&point);
    }
    for (row, prediction) in pool.outer_iter().zip(score(&pool)) {
        consider(row, RandomForestSource::Pool, prediction);
    }

    let mut order: Vec<_> = (0..search.values.len()).collect();
    order.sort_by(|&i, &j| search.values[i].partial_cmp(&search.values[j]).unwrap());
    let mut starts = HashSet::new();
    let rows: Vec<_> = order
        .into_iter()
        .filter(|&i| starts.insert(key(search.points.row(i))))
        .take(options.local_starts)
        .collect();
    let mut centers = search.points.select(Axis(0), &rows);
    let mut center_scores = score(&centers);
    let mut acquisition_rows = pool.nrows() + centers.nrows();
    let mut fraction = vec![0.25; centers.nrows()];
    let mut widths = bounds.lengths();
    let mut minimum = vec![0.0; bounds.dimension()];
    for &j in integer_variables {
        widths[j] = bounds.upper()[j].floor() - bounds.lower()[j].ceil();
        minimum[j] = 1.0;
    }
    let free: Vec<_> = (0..widths.len()).filter(|&j| widths[j] > 0.0).collect();
    let mut probes = Array2::zeros((2 * centers.nrows(), bounds.dimension()));
    for _ in 0..options.local_steps {
        if free.is_empty() {
            break;
        }
        for (i, center) in centers.outer_iter().enumerate() {
            let j = free[search.rng.random_range(0..free.len())];
            let step = (fraction[i] * widths[j]).max(minimum[j]);
            for (k, shift) in [-step, step].into_iter().enumerate() {
                let mut probe = center.to_owned();
                probe[j] = (probe[j] + shift).clamp(bounds.lower()[j], bounds.upper()[j]);
                probes
                    .row_mut(2 * i + k)
                    .assign(&search.domain.project(probe.view(), bounds)?);
            }
        }
        let gains = score(&probes);
        acquisition_rows += probes.nrows();
        for (row, &prediction) in probes.outer_iter().zip(&gains) {
            consider(row, RandomForestSource::Local, prediction);
        }
        for (i, mut center) in centers.outer_iter_mut().enumerate() {
            let left = 2 * i;
            let better = left + usize::from(gains[left + 1].improvement > gains[left].improvement);
            if gains[better].improvement > center_scores[i].improvement {
                center.assign(&probes.row(better));
                center_scores[i] = gains[better];
            } else {
                fraction[i] *= 0.5;
            }
        }
    }
    let (point, source, prediction) = winner.ok_or_else(|| {
        DesignOptError::Numerical("The forest produced no usable improvement score.".into())
    })?;
    Ok(Trial {
        point,
        source,
        prediction: Some(prediction),
        acquisition_rows,
    })
}

/// Minimize a scalar merit with a random forest and expected improvement.
///
/// The problem requires finite bounds and widths. Integer variables and constraints
/// are optional. The forest needs at least one finite initial merit. The result
/// retains the best observation and its constraint residuals.
///
/// # Errors
///
/// Returns an error for invalid controls, bounds or starts, or if an evaluation fails.
pub fn random_forest_optimization(
    problem: &mut PointProblem<'_, '_>,
    options: &RandomForestOptions,
    mut progress: Option<&mut RandomForestProgressCallback<'_>>,
) -> Result<SequentialModelResult<RandomForestIteration>> {
    options.validate()?;
    validate_batch(
        "random_candidates",
        options.random_candidates,
        problem.bounds.dimension(),
    )?;
    let mut search = SequentialSearch::new(
        problem,
        options.initial_evaluations,
        options.max_evaluations,
        options.seed,
        &options.evaluation,
    )?;
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut model_fits = 0;
    let mut acquisition_rows = 0;
    while search.status.is_none() && n_iterations < options.max_iterations {
        let iteration: usize = n_iterations + 1;
        let trial = if iteration.is_multiple_of(options.random_interval) {
            let draw = sample_box(&search.bounds, 1, &mut search.rng)?;
            Trial {
                point: search.domain.project(draw.row(0), &search.bounds)?,
                source: RandomForestSource::Random,
                prediction: None,
                acquisition_rows: 0,
            }
        } else {
            let trial = maximize_improvement(&mut search, &problem.integer_variables, options)?;
            model_fits += 1;
            acquisition_rows += trial.acquisition_rows;
            trial
        };
        let observed = search.observe(problem, trial.point.view())?;
        n_iterations = iteration;
        let record = RandomForestIteration {
            iteration,
            point: search.point.clone(),
            objective_value: search.value,
            trial_point: trial.point,
            trial_value: observed,
            source: trial.source,
            predicted_mean: trial.prediction.map(|p| p.mean),
            predicted_standard_deviation: trial.prediction.map(|p| p.deviation),
            expected_improvement: trial.prediction.map(|p| p.improvement),
            acquisition_rows: trial.acquisition_rows,
            counts: search.counts(model_fits),
            elapsed_seconds: search.elapsed_seconds(),
        };
        if progress.as_mut().is_some_and(|callback| callback(&record)) {
            search.status = Some(OptimizationStatus::Stopped);
        }
        if options.retain_history {
            retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |step| step.iteration,
            );
        }
    }
    search.finish(problem, history, n_iterations, model_fits, acquisition_rows)
}
