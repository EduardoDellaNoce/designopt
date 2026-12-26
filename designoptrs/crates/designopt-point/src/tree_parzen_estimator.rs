//! Tree-structured Parzen estimator (TPE) search in a finite box.
//!
//! TPE (Bergstra et al., 2011) ranks finite observations by scalar merit.
//! A low quantile splits the designs into two groups. Each group has a
//! Parzen density, an average of kernels centered at its observations.
//! The density `l(x)` describes the lower group and `g(x)` describes the rest.
//! A broad kernel at the box center gives even an empty group a density.
//! The kernels respect the bounds. For each integer coordinate, the model
//! integrates the kernel over the unit bin around each admissible integer.
//!
//! Suppose the probability of a merit below a threshold is `p`, with `0 < p < 1`.
//! The model assumes that merit affects the design density only through this split.
//! By Bayes' rule, expected improvement over the threshold is then proportional
//! to `1 / (p + (1 - p) * g(x) / l(x))`. The search draws candidates from `l`
//! and evaluates the one with the largest `log(l) - log(g)`. The logarithms
//! avoid division by small probabilities.
//!
//! Ranks approximate the threshold. Ties retain observation order, so equal
//! merits can occur in both groups. Constraints affect only the scalar merit
//! used for ranking and the feasibility of the returned design. The model
//! uses the same variables in every design. Designs can repeat. The search gives
//! no certificate of stationarity or global optimality.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, Axis};

use crate::parzen::{fit_parzen, validate_parzen_bounds};
use crate::results::retain_record;
use crate::sequential_model::{
    SequentialModelResult, SequentialSearch, validate_batch, validate_evaluation,
};
use crate::workflow::PointProblem;
use crate::{EvaluationCounts, EvaluationOptions, OptimizationStatus};

/// Controls for [`tree_parzen_estimator`].
#[derive(Clone, Debug)]
pub struct TreeParzenEstimatorOptions {
    /// Lower quantile in [0.1, 0.25]. Default 0.2.
    /// The lower group contains the first `ceil(gamma * n)` of `n` ranked observations.
    pub gamma: f64,
    /// Initial batch size, at least 2 and at least the supplied design count.
    /// Random designs fill the remaining rows. Default 10.
    pub n_startup: usize,
    /// Positive number of candidates scored per trial. Default 64.
    /// Fewer draws cost less but can miss a high density ratio.
    pub n_candidates: usize,
    /// Use one mixture component for all coordinates. Default true.
    /// False selects components independently and can lose associations between variables.
    pub multivariate: bool,
    /// Combined objective and constraint row cap. Zero prevents all evaluations. Default 100.
    pub max_evaluations: usize,
    /// Maximum trials after initialization. Zero allows initialization alone. Default 100.
    pub max_iterations: usize,
    /// Merit policy for the scalar objective. Default no constraint terms.
    pub evaluation: EvaluationOptions,
    /// Seed of the ChaCha8 stream for initialization and candidate draws. Default 0.
    pub seed: u64,
    /// Keep iteration records independently of the progress callback. Default true.
    pub retain_history: bool,
    /// Positive spacing of retained iterations. The first and latest also qualify. Default 1.
    pub history_stride: usize,
    /// Positive cap on the latest selected records. Default `None` keeps all selected records.
    pub history_limit: Option<usize>,
    /// Include candidate designs and log density ratios in each record. Default true.
    pub retain_candidates: bool,
}

impl Default for TreeParzenEstimatorOptions {
    fn default() -> Self {
        Self {
            gamma: 0.2,
            n_startup: 10,
            n_candidates: 64,
            multivariate: true,
            max_evaluations: 100,
            max_iterations: 100,
            evaluation: EvaluationOptions::default(),
            seed: 0,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_candidates: true,
        }
    }
}

impl TreeParzenEstimatorOptions {
    /// Check the split, batch sizes, history settings and merit policy before sampling.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an out-of-range setting or a scalarizer on the scalar objective.
    pub fn validate(&self) -> Result<()> {
        for (valid, message) in [
            (
                (0.1..=0.25).contains(&self.gamma),
                "gamma must lie in [0.1, 0.25]",
            ),
            (self.n_startup >= 2, "n_startup must be at least 2"),
            (self.n_candidates > 0, "n_candidates must be positive"),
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
        validate_batch("n_candidates", self.n_candidates, 1)?;
        validate_evaluation(&self.evaluation)
    }
}

/// One quantile split, its candidates and the observed trial.
#[derive(Clone, Debug, serde::Serialize)]
pub struct TreeParzenEstimatorIteration {
    /// One-based trial number after initialization, before history thinning.
    pub iteration: usize,
    /// Best observed design after this trial.
    pub point: Array1<f64>,
    /// Scalar merit at [`Self::point`].
    pub objective_value: f64,
    /// Zero-based row indices into `observed_points` in ascending merit order before this trial.
    pub ranked_indices: Vec<usize>,
    /// Number of leading rows of [`Self::ranked_indices`] in the lower group.
    pub split_index: usize,
    /// One candidate per row in original units, or `None` when omitted.
    pub candidate_points: Option<Array2<f64>>,
    /// Log density ratios in draw order, or `None` when omitted.
    pub log_ratios: Option<Array1<f64>>,
    /// Zero-based index of the first candidate with the largest log density ratio.
    pub trial_index: usize,
    /// Evaluated candidate in original units.
    pub trial_point: Array1<f64>,
    /// Observed merit. Positive infinity marks a rejected trial.
    pub trial_value: f64,
    /// Cumulative work, including two density fits per trial.
    pub counts: EvaluationCounts,
    /// Seconds since initialization began.
    pub elapsed_seconds: f64,
}

/// Called after every completed trial, including those omitted from history. True requests a stop.
pub type TreeParzenEstimatorProgressCallback<'a> =
    dyn FnMut(&TreeParzenEstimatorIteration) -> bool + 'a;

/// Minimize scalar merit by sampling and comparing bounded Parzen densities.
///
/// The problem requires a finite box with finite widths. Each admissible integer
/// must have magnitude below `2^52` for exact half-unit bin edges. The result
/// includes the best observation and its constraint witness.
///
/// # Errors
///
/// Returns an error for invalid options, bounds, integer indices, initial designs
/// or callback outputs. Callback errors propagate unchanged.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::tree_parzen_estimator::{TreeParzenEstimatorOptions, tree_parzen_estimator};
/// use designopt_point::workflow::PointProblem;
/// use ndarray::{ArrayView1, array};
///
/// let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 3.0).powi(2));
/// let bounds = PointBounds::new(array![0.0], array![5.0])?;
/// let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
/// problem.integer_variables = vec![0];
/// let options = TreeParzenEstimatorOptions { max_evaluations: 20, seed: 3, ..Default::default() };
/// let result = tree_parzen_estimator(&mut problem, &options, None)?;
/// assert_eq!(result.point, array![3.0]);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn tree_parzen_estimator(
    problem: &mut PointProblem<'_, '_>,
    options: &TreeParzenEstimatorOptions,
    mut progress: Option<&mut TreeParzenEstimatorProgressCallback<'_>>,
) -> Result<SequentialModelResult<TreeParzenEstimatorIteration>> {
    options.validate()?;
    validate_batch(
        "n_candidates",
        options.n_candidates,
        problem.bounds.dimension(),
    )?;
    let bounds = validate_parzen_bounds(&problem.bounds.finite_box()?, &problem.integer_variables)?;
    let mut search = SequentialSearch::new(
        problem,
        options.n_startup,
        options.max_evaluations,
        options.seed,
        &options.evaluation,
    )?;
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut model_fits = 0;
    let mut acquisition_rows = 0;
    while search.status.is_none() && n_iterations < options.max_iterations {
        let mut ranked_indices: Vec<_> = (0..search.values.len()).collect();
        ranked_indices.sort_by(|&a, &b| {
            search.values[a]
                .partial_cmp(&search.values[b])
                .expect("finite merits")
        });
        let split_index = (options.gamma * ranked_indices.len() as f64).ceil() as usize;
        let (lower_rows, rest_rows) = ranked_indices.split_at(split_index);
        let lower = fit_parzen(
            search.points.select(Axis(0), lower_rows).view(),
            &bounds,
            options.multivariate,
        );
        let rest = fit_parzen(
            search.points.select(Axis(0), rest_rows).view(),
            &bounds,
            options.multivariate,
        );
        model_fits += 2;

        let candidates = lower.sample(options.n_candidates, &mut search.rng);
        let log_ratios =
            lower.log_probability(candidates.view()) - rest.log_probability(candidates.view());
        acquisition_rows += candidates.nrows();
        if log_ratios.iter().any(|score| !score.is_finite()) {
            search.status = Some(OptimizationStatus::NumericalError);
            break;
        }
        let mut trial_index = 0;
        for i in 1..log_ratios.len() {
            if log_ratios[i] > log_ratios[trial_index] {
                trial_index = i;
            }
        }
        let trial = candidates.row(trial_index);
        let trial_value = search.observe(problem, trial)?;
        n_iterations += 1;

        if options.retain_history || progress.is_some() {
            let record = TreeParzenEstimatorIteration {
                iteration: n_iterations,
                point: search.point.clone(),
                objective_value: search.value,
                ranked_indices,
                split_index,
                trial_index,
                trial_point: trial.to_owned(),
                trial_value,
                candidate_points: options.retain_candidates.then_some(candidates),
                log_ratios: options.retain_candidates.then_some(log_ratios),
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
    }
    search.finish(problem, history, n_iterations, model_fits, acquisition_rows)
}
