//! Select expensive observations by expected improvement of a scalar score or Pareto volume.
//!
//! Pareto efficient global optimization (ParEGO, Knowles, 2006) draws weights
//! uniformly on the unit simplex at each step. Each objective spans its observed
//! range from zero to one. Constant columns contribute zero. The augmented
//! Chebyshev score adds a fraction of the sum of weighted objectives to their
//! maximum. Changing weights explores different tradeoffs. A Gaussian process
//! models the new score of every observation. Expected improvement measures
//! the expected decrease below the best feasible score, or the best observed
//! score until a feasible design exists.
//!
//! Expected hypervolume improvement (EHVI, Emmerich, Giannakoglou and Naujoks,
//! 2006) uses independent Gaussian processes for the minimized objectives.
//! The gain is the volume between a new objective row and a fixed reference
//! that the feasible archive does not already dominate. In the plane the front
//! divides the free region into vertical strips. Independence makes each
//! expected area the product of an expected width and height. In higher
//! dimensions Monte Carlo sampling estimates this gain from predicted
//! objective rows and uniform points within their boxes. Shared random draws
//! aid comparisons.
//!
//! Both methods use latent predictions for deterministic responses. They
//! maximize the acquisition over a finite trial set in the projected box.
//! Constraints filter the archive and the improvement baseline. They do not
//! restrict trials, so the objective must accept infeasible designs. A narrow
//! feasible region can be missed. The archive establishes nondominance only
//! among feasible observations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod ehvi;

use std::collections::{HashSet, VecDeque};
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result, sample_box};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate};
use rand::{Rng, distr::Open01};
use rand_chacha::ChaCha8Rng;

use crate::bayesian::{
    GaussianProcess, GaussianProcessFitOptions, UncertaintyKind, expected_improvement,
};
use crate::constrained::{ConstraintResiduals, ConstraintTolerances};
use crate::hypervolume::pareto_hypervolume;
use crate::multiobjective::achievement_scalarizing_function;
use crate::population::{
    IntegerDomain, IntegerProjection, ParetoProblem, multiobjective_channel, nondominated_mask,
};
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationReservation, OptimizationStatus,
};

/// Acquisition score to maximize over the trial set.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MultiobjectiveBayesianAcquisition {
    /// Expected decrease of the current weighted score.
    ParEgo,
    /// Expected gain in dominated volume.
    Ehvi,
}

impl MultiobjectiveBayesianAcquisition {
    /// Available acquisitions in declaration order.
    pub const ALL: [Self; 2] = [Self::ParEgo, Self::Ehvi];

    /// Return the stable interface name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParEgo => "parego",
            Self::Ehvi => "ehvi",
        }
    }

    /// Parse an acquisition name. Unknown names give `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|item| designopt_core::choice_names::choice_name_matches(name, item.as_str()))
    }
}
designopt_core::assert_choice_names!(MultiobjectiveBayesianAcquisition);

/// Controls for [`multiobjective_bayesian_optimization()`].
#[derive(Clone, Debug)]
pub struct MultiobjectiveBayesianOptions {
    /// Score to maximize. The default is ParEGO.
    pub acquisition: MultiobjectiveBayesianAcquisition,
    /// Positive initial batch size before duplicate removal. The default is 10.
    pub initial_evaluations: usize,
    /// Positive trial count before duplicate removal. The default is 256.
    /// With at least three trials the last two are the lower and upper bounds.
    /// Fewer trials reduce work but can miss acquisition peaks.
    pub trial_batch_size: usize,
    /// Maximum observations after initialization. The default is 30.
    pub max_iterations: usize,
    /// Additional cap on all objective and nonlinear constraint rows, including final checks.
    /// The default `None` uses only the ledger budget.
    pub max_evaluations: Option<usize>,
    /// Shared row ledger. The default `None` starts a fresh ledger.
    pub evaluation_ledger: Option<EvaluationLedger>,
    /// Positive finite multiplier of the weighted sum for ParEGO. The default is 0.05.
    pub augmentation: f64,
    /// Fixed finite vector in objective units. Only rows strictly below it add volume.
    /// The default `None` adds 10% of each initial range to its maximum, including infeasible rows.
    /// Constant columns use 10% of their magnitude, or one for zero.
    pub hypervolume_reference_point: Option<Array1<f64>>,
    /// Positive draws per trial, required only for EHVI above two objectives.
    /// The default `None` keeps exact planar integration. Archive volumes always use exact geometry.
    /// Fewer draws save work but increase ranking errors.
    pub monte_carlo_samples: Option<usize>,
    /// Fit covariance parameters by maximum likelihood. The default is true.
    /// False uses starting values to save work and can reduce prediction accuracy.
    pub fit_hyperparameters: bool,
    /// Keep fitted models in each retained iteration. The default is true.
    pub retain_surrogates: bool,
    /// Keep the first, latest and each stride-aligned step. Positive, with default 1.
    pub history_stride: usize,
    /// Positive cap on retained records. The default `None` keeps all selected steps.
    pub history_limit: Option<usize>,
}

impl Default for MultiobjectiveBayesianOptions {
    fn default() -> Self {
        Self {
            acquisition: MultiobjectiveBayesianAcquisition::ParEgo,
            initial_evaluations: 10,
            trial_batch_size: 256,
            max_iterations: 30,
            max_evaluations: None,
            evaluation_ledger: None,
            augmentation: 0.05,
            hypervolume_reference_point: None,
            monte_carlo_samples: None,
            fit_hyperparameters: true,
            retain_surrogates: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl MultiobjectiveBayesianOptions {
    /// Validate the options before sampling or calling the objective.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or combinations. The first
    /// objective batch determines the required reference width and sampling policy.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("initial_evaluations", self.initial_evaluations),
            ("trial_batch_size", self.trial_batch_size),
            ("history_stride", self.history_stride),
            ("history_limit", self.history_limit.unwrap_or(1)),
            ("monte_carlo_samples", self.monte_carlo_samples.unwrap_or(1)),
        ] {
            if value == 0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be positive."
                )));
            }
        }
        if !self.augmentation.is_finite() || self.augmentation <= 0.0 {
            return invalid("augmentation must be finite and positive.");
        }
        if self.acquisition == MultiobjectiveBayesianAcquisition::Ehvi && self.augmentation != 0.05
        {
            return invalid("Only ParEGO accepts a custom augmentation.");
        }
        if self.acquisition == MultiobjectiveBayesianAcquisition::ParEgo
            && self.monte_carlo_samples.is_some()
        {
            return invalid("monte_carlo_samples requires EHVI.");
        }
        if let Some(point) = &self.hypervolume_reference_point
            && (point.len() < 2 || point.iter().any(|x| !x.is_finite()))
        {
            return invalid("hypervolume_reference_point requires at least two finite values.");
        }
        Ok(())
    }

    fn validate_width(&self, width: usize) -> Result<()> {
        if width < 2 {
            return invalid(
                "Multiobjective Bayesian optimization requires at least two objectives.",
            );
        }
        if self
            .hypervolume_reference_point
            .as_ref()
            .is_some_and(|point| point.len() != width)
        {
            return invalid("hypervolume_reference_point requires one value per objective.");
        }
        if self.acquisition == MultiobjectiveBayesianAcquisition::Ehvi
            && (width > 2) != self.monte_carlo_samples.is_some()
        {
            return invalid(
                "EHVI accepts and requires monte_carlo_samples only above two objectives.",
            );
        }
        Ok(())
    }
}

/// One acquisition search and its new observation.
#[derive(Clone, Debug)]
pub struct MultiobjectiveBayesianIteration {
    /// One-based search index.
    pub iteration: usize,
    /// Cumulative callback counts and completed acquisition searches.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds from initialization through this step.
    pub elapsed_seconds: f64,
    /// Symmetric nearest-neighbor distance between the old and new fronts.
    /// Infinity marks an empty or resized front or an unrepresentable distance.
    pub front_change: f64,
    /// Successive steps with zero archive movement.
    pub stall_iterations: usize,
    /// Selected trial as a one-row matrix.
    pub offspring: Array2<f64>,
    /// New objective row.
    pub offspring_objectives: Array2<f64>,
    /// All observed designs through this step.
    pub population: Array2<f64>,
    /// Objective rows in population order.
    pub population_objectives: Array2<f64>,
    /// Sum of positive residual excesses over their tolerances per design.
    pub population_violations: Array1<f64>,
    /// Feasible front membership in population order.
    pub nondominated: Array1<bool>,
    /// Feasible nondominated designs.
    pub pareto_designs: Array2<f64>,
    /// Objective rows of the archive.
    pub pareto_objectives: Array2<f64>,
    /// Archive volume, or `None` outside the supported numerical range.
    pub hypervolume: Option<f64>,
    /// Score used to select the observation.
    pub acquisition: MultiobjectiveBayesianAcquisition,
    /// ParEGO multipliers in objective order, or `None` for EHVI.
    pub weights: Option<Array1<f64>>,
    /// Distinct new candidates, one design per row.
    pub trial_points: Array2<f64>,
    /// Acquisition value of each trial, in scalar score or volume units.
    pub predicted_improvement: Array1<f64>,
    /// ParEGO score model or EHVI models in objective order. Empty without retention.
    pub surrogates: Vec<GaussianProcess>,
    /// Fit likelihoods in model order, also available without model retention.
    pub log_marginal_likelihoods: Array1<f64>,
    /// Number of observations per model, excluding the new observation.
    pub training_sample_count: usize,
}

/// Return true to stop after the new observation and before final qualification.
pub type MultiobjectiveBayesianProgressCallback<'a> =
    dyn FnMut(&MultiobjectiveBayesianIteration) -> bool + 'a;

/// Archive and acquisition evidence of [`multiobjective_bayesian_optimization()`].
#[derive(Clone, Debug)]
pub struct MultiobjectiveBayesianResult {
    /// Feasible nondominated observations. A denied final check keeps the observed archive.
    pub pareto_designs: Array2<f64>,
    /// Objective rows of the returned archive.
    pub pareto_objectives: Array2<f64>,
    /// Final stop reason. A denied archive check gives [`OptimizationStatus::MaxEvaluations`].
    pub status: OptimizationStatus,
    /// Search termination before the archive check.
    pub solver_status: OptimizationStatus,
    /// Always false because the acquisition search provides no convergence certificate.
    pub success: bool,
    /// True for a nonempty qualified archive. A denied initial or final check gives `None`.
    pub feasible: Option<bool>,
    /// True when the iteration or evaluation budget stopped the search or final check.
    pub budget_exhausted: bool,
    /// Whether the required observations for the archive verdict were available.
    pub qualification_available: bool,
    /// Largest raw residual violation over the qualified archive, or `None` without a qualified row.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Completed observations after initialization, independent of history retention.
    pub n_iterations: usize,
    /// Callback work including qualification. Subproblems count completed acquisition searches.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds for the entire call.
    pub elapsed_seconds: f64,
    /// Retained acquisition steps in order.
    pub history: Vec<MultiobjectiveBayesianIteration>,
    /// Observed designs, or the planned initial designs if the initial batch was denied.
    pub final_population: Array2<f64>,
    /// Objective rows of the population. Zero columns for a denied initial batch.
    pub final_population_objectives: Array2<f64>,
    /// Residuals at observation time. A denied initial batch gives `None`.
    pub final_population_constraints: Option<Vec<ConstraintResiduals>>,
    /// Replay state before the first draw for a [`ChaCha8Rng`], or `None` for other generators.
    pub initial_rng_state: Option<ChaCha8Rng>,
    /// Fixed reference in objective units, or `None` if unavailable.
    pub hypervolume_reference_point: Option<Array1<f64>>,
    /// Qualified archive volume, or `None` if qualification or geometry was unavailable.
    pub final_hypervolume: Option<f64>,
    /// Completed fits, including those before a denied observation.
    pub model_fits: usize,
    /// Designs scored across all searches, including a search before a denied observation.
    pub acquisition_rows: usize,
}

fn invalid<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}

/// Keep the first occurrence of each projected row, treating signed zeros as equal.
fn projected_rows(
    domain: &IntegerDomain,
    bounds: &DesignBox,
    mut proposals: Array2<f64>,
    observed: Option<&Array2<f64>>,
) -> Result<Array2<f64>> {
    let key = |row: ArrayView1<'_, f64>| {
        row.iter()
            .map(|&x| if x == 0.0 { 0 } else { x.to_bits() })
            .collect::<Vec<_>>()
    };
    let mut seen = HashSet::new();
    if let Some(observed) = observed {
        seen.extend(observed.rows().into_iter().map(key));
    }
    let mut keep = Vec::new();
    for (i, mut row) in proposals.rows_mut().into_iter().enumerate() {
        let projected = domain.project(row.view(), bounds)?;
        if seen.insert(key(projected.view())) {
            row.assign(&projected);
            keep.push(i);
        }
    }
    Ok(proposals.select(Axis(0), &keep))
}

/// Charge complete callback batches separately. A denied constraint batch
/// leaves the objective rows in the counts but adds no partial observation.
struct RowBudget {
    ledger: EvaluationLedger,
    cap: Option<usize>,
}

struct Observations {
    values: Array2<f64>,
    residuals: Vec<ConstraintResiduals>,
}

impl RowBudget {
    fn reserve(&self, objectives: usize, constraints: usize) -> Option<EvaluationReservation> {
        if self.cap.is_some_and(|cap| {
            objectives + constraints > cap.saturating_sub(self.ledger.counts().total())
        }) {
            return None;
        }
        self.ledger.reserve(objectives, constraints).ok()
    }

    fn constraints(
        &self,
        problem: &mut ParetoProblem<'_, '_>,
        points: ArrayView2<'_, f64>,
    ) -> Result<Option<Vec<ConstraintResiduals>>> {
        let Some(constraints) = problem.constraints.as_mut() else {
            let empty = ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0))?;
            return Ok(Some(vec![empty; points.nrows()]));
        };
        let Some(mut rows) = self.reserve(0, points.nrows()) else {
            return Ok(None);
        };
        constraints.evaluate_channel(points, &mut rows).map(Some)
    }

    fn observe(
        &self,
        problem: &mut ParetoProblem<'_, '_>,
        points: ArrayView2<'_, f64>,
        options: &MultiobjectiveBayesianOptions,
        previous_width: Option<usize>,
    ) -> Result<Option<Observations>> {
        let Some(mut rows) = self.reserve(points.nrows(), 0) else {
            return Ok(None);
        };
        let observations = multiobjective_channel(problem.objective, points, &mut rows)?;
        let width = previous_width.unwrap_or(observations[0].len());
        let mut values = Array2::zeros((points.nrows(), width));
        for (mut dest, response) in values.rows_mut().into_iter().zip(observations) {
            if response.len() != width || response.iter().any(|x| !x.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "Each objective row must be finite and have the same width.".into(),
                ));
            }
            dest.assign(&response);
        }
        options.validate_width(width)?;
        Ok(self
            .constraints(problem, points)?
            .map(|residuals| Observations { values, residuals }))
    }

    fn counts(&self, searches: usize) -> EvaluationCounts {
        EvaluationCounts {
            subproblems: searches,
            ..self.ledger.counts()
        }
    }

    fn depleted(&self) -> bool {
        self.ledger.exhausted()
            || self.ledger.remaining() == Some(0)
            || self
                .cap
                .is_some_and(|cap| self.ledger.counts().total() >= cap)
    }
}

/// Choose a fixed reference strictly above every initial observation, if representable.
fn initial_reference(values: &Array2<f64>) -> Option<Array1<f64>> {
    let mut reference = Array1::zeros(values.ncols());
    for (entry, column) in reference.iter_mut().zip(values.columns()) {
        let low = column.fold(f64::INFINITY, |a, b| a.min(*b));
        let high = column.fold(f64::NEG_INFINITY, |a, b| a.max(*b));
        let margin = if low != high {
            0.1 * high - 0.1 * low
        } else if high == 0.0 {
            1.0
        } else {
            0.1 * high.abs()
        };
        let candidate = high + margin;
        *entry = if candidate > high && candidate.is_finite() {
            candidate
        } else {
            high.next_up()
        };
        if !entry.is_finite() {
            return None;
        }
    }
    Some(reference)
}

fn parego_scores(
    values: &Array2<f64>,
    weights: &Array1<f64>,
    augmentation: f64,
) -> Result<Array1<f64>> {
    let mut normalized = values.clone();
    for mut column in normalized.columns_mut() {
        let low = column.fold(f64::INFINITY, |a, b| a.min(*b));
        let high = column.fold(f64::NEG_INFINITY, |a, b| a.max(*b));
        // Subtract before dividing to preserve nearby values with a large
        // common offset. Halve only when the range overflows.
        let scale = if (high - low).is_finite() { 1.0 } else { 0.5 };
        let range = high * scale - low * scale;
        if range == 0.0 {
            column.fill(0.0);
        } else {
            column.mapv_inplace(|x| (x * scale - low * scale) / range);
        }
    }
    // ParEGO multiplies by its weights. The achievement function divides.
    achievement_scalarizing_function(
        normalized.view(),
        Array1::zeros(weights.len()).view(),
        weights.mapv(f64::recip).view(),
        augmentation,
    )
}

struct Archive {
    indices: Vec<usize>,
    objectives: Array2<f64>,
    violations: Array1<f64>,
    mask: Array1<bool>,
}

impl Archive {
    fn from_observations(
        values: &Array2<f64>,
        residuals: &[ConstraintResiduals],
        tolerances: &ConstraintTolerances,
    ) -> Result<Self> {
        let mut feasible = Vec::new();
        let mut violations = Array1::zeros(values.nrows());
        for (i, row) in residuals.iter().enumerate() {
            if row.feasible(tolerances)? {
                feasible.push(i);
            }
            violations[i] = row
                .inequality
                .iter()
                .zip(&tolerances.inequality)
                .map(|(x, t)| (x - t).max(0.0))
                .chain(
                    row.equality
                        .iter()
                        .zip(&tolerances.equality)
                        .map(|(x, t)| (x.abs() - t).max(0.0)),
                )
                .sum();
        }
        let front = nondominated_mask(values.select(Axis(0), &feasible).view(), 0.0)?;
        let mut mask = Array1::from_elem(values.nrows(), false);
        let mut indices = Vec::new();
        for (index, keep) in feasible.into_iter().zip(front) {
            if keep {
                indices.push(index);
                mask[index] = true;
            }
        }
        Ok(Self {
            objectives: values.select(Axis(0), &indices),
            indices,
            violations,
            mask,
        })
    }

    fn change(&self, previous: &Self) -> f64 {
        if previous.indices.is_empty() || self.indices.len() != previous.indices.len() {
            return f64::INFINITY;
        }
        if self.indices == previous.indices {
            return 0.0;
        }
        let directed = |a: &Self, b: &Self| {
            a.objectives
                .rows()
                .into_iter()
                .map(|x| {
                    b.objectives
                        .rows()
                        .into_iter()
                        .map(|y| {
                            x.iter()
                                .zip(y)
                                .fold(0.0_f64, |norm, (a, b)| norm.hypot(a - b))
                        })
                        .fold(f64::INFINITY, f64::min)
                })
                .fold(0.0, f64::max)
        };
        directed(self, previous).max(directed(previous, self))
    }
}

struct Search {
    models: Vec<GaussianProcess>,
    weights: Option<Array1<f64>>,
    scores: Array1<f64>,
}

/// Acquisition work includes completed fits even when a later fit or observation fails.
#[derive(Default)]
struct Work {
    model_fits: usize,
    acquisition_rows: usize,
    searches: usize,
}

impl Work {
    fn acquire(
        &mut self,
        data: (&Array2<f64>, &Array2<f64>),
        archive: &Archive,
        trials: &Array2<f64>,
        reference: &Array1<f64>,
        options: &MultiobjectiveBayesianOptions,
        rng: &mut impl Rng,
    ) -> Result<Search> {
        let (points, values) = data;
        let settings = GaussianProcessFitOptions {
            optimize_hyperparameters: options.fit_hyperparameters,
            ..Default::default()
        };
        let fit =
            |column: ArrayView1<'_, f64>| GaussianProcess::fit(points.view(), column, &settings);
        let mut models = Vec::new();
        let mut weights = None;
        let scores = match options.acquisition {
            MultiobjectiveBayesianAcquisition::ParEgo => {
                // Independent exponential draws divided by their sum give a uniform simplex draw.
                let mut draw =
                    Array1::from_shape_fn(values.ncols(), |_| -rng.sample::<f64, _>(Open01).ln());
                draw /= draw.sum();
                let responses = parego_scores(values, &draw, options.augmentation)?;
                weights = Some(draw);
                models.push(fit(responses.view())?);
                self.model_fits += 1;
                let best = responses
                    .iter()
                    .zip(&archive.mask)
                    .filter(|(_, keep)| archive.indices.is_empty() || **keep)
                    .map(|(&value, _)| value)
                    .fold(f64::INFINITY, f64::min);
                expected_improvement(trials.view(), &models[0], best, 0.0)?
            }
            MultiobjectiveBayesianAcquisition::Ehvi => {
                for column in values.columns() {
                    models.push(fit(column)?);
                    self.model_fits += 1;
                }
                let mut means = Array2::zeros((trials.nrows(), values.ncols()));
                let mut deviations = Array2::zeros(means.dim());
                for (j, model) in models.iter().enumerate() {
                    let prediction = model.predict(trials.view(), UncertaintyKind::Latent)?;
                    means.column_mut(j).assign(&prediction.mean());
                    deviations
                        .column_mut(j)
                        .assign(&prediction.standard_deviation());
                }
                ehvi::expected_gain(
                    &means,
                    &deviations,
                    &archive.objectives,
                    reference,
                    options.monte_carlo_samples,
                    rng,
                )?
            }
        };
        self.acquisition_rows += trials.nrows();
        if scores.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Numerical(
                "The acquisition exceeds the supported range.".into(),
            ));
        }
        self.searches += 1;
        Ok(Search {
            models,
            weights,
            scores,
        })
    }
}

/// Search for feasible tradeoffs with one new design per acquisition.
///
/// Minimize at least two finite objectives in a finite box with finite widths.
/// Supply up to `initial_evaluations` starting rows. Uniform samples fill the
/// remaining slots. Projection rounds integer coordinates to nearest, ties
/// to even. The progress callback sees each completed step, including steps
/// dropped by history thinning. The final check follows [`ParetoProblem::verify_final_archive`].
///
/// [`OptimizationStatus::NoFeasibleStep`] means the trial set contained no new design.
/// [`OptimizationStatus::NumericalError`] means the reference, fit or acquisition was unavailable.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, bounds, initial rows, integer
/// coordinates, tolerances, objective count or reference width. Callback errors
/// propagate. Nonfinite objectives or changes of objective width give `Evaluation`.
///
/// # Examples
///
/// ```
/// use designopt_core::DesignBox;
/// use designopt_point::multiobjective_bayesian_optimization::{
///     MultiobjectiveBayesianAcquisition, MultiobjectiveBayesianOptions, multiobjective_bayesian_optimization,
/// };
/// use designopt_point::population::ParetoProblem;
/// use ndarray::{array, ArrayView1};
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
///
/// let bounds = DesignBox::new(array![0.0], array![1.0])?;
/// let mut costs = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1.0 - x[0]]);
/// let mut problem = ParetoProblem::new(&mut costs, &bounds);
/// let options = MultiobjectiveBayesianOptions {
///     acquisition: MultiobjectiveBayesianAcquisition::Ehvi,
///     initial_evaluations: 2, max_iterations: 1, ..Default::default()
/// };
/// let result = multiobjective_bayesian_optimization(
///     &mut problem, Some(array![[0.0], [1.0]].view()),
///     &mut ChaCha8Rng::seed_from_u64(3), &options, None,
/// )?;
/// assert_eq!((result.counts.objective, result.model_fits, result.pareto_designs.nrows()), (3, 2, 3));
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn multiobjective_bayesian_optimization(
    problem: &mut ParetoProblem<'_, '_>,
    initial: Option<ArrayView2<'_, f64>>,
    rng: &mut (impl Rng + 'static),
    options: &MultiobjectiveBayesianOptions,
    mut progress: Option<&mut MultiobjectiveBayesianProgressCallback<'_>>,
) -> Result<MultiobjectiveBayesianResult> {
    let started = Instant::now();
    options.validate()?;
    let bounds = problem.bounds;
    for (name, rows) in [
        ("initial_evaluations", options.initial_evaluations),
        ("trial_batch_size", options.trial_batch_size),
    ] {
        crate::sequential_model::validate_batch(name, rows, bounds.dimension())?;
    }
    if bounds.lengths().iter().any(|x| !x.is_finite()) {
        return invalid("Multiobjective Bayesian optimization requires finite bounds and widths.");
    }
    let initial =
        initial.unwrap_or_else(|| ArrayView2::from_shape((0, bounds.dimension()), &[]).unwrap());
    if initial.nrows() > options.initial_evaluations || initial.ncols() != bounds.dimension() {
        return invalid(
            "Initial designs must fit initial_evaluations and match the box dimension.",
        );
    }
    if bounds.contains(initial)?.iter().any(|inside| !inside) {
        return invalid("Initial designs must be finite and inside the box.");
    }
    let domain = IntegerDomain::from_parts(
        bounds,
        &problem.integer_variables,
        IntegerProjection::TiesToEven,
    )?;
    if let Some(constraints) = &problem.constraints {
        let t = &constraints.tolerances;
        ConstraintTolerances::new(t.inequality.clone(), t.equality.clone())?;
    }

    let budget = RowBudget {
        ledger: options
            .evaluation_ledger
            .clone()
            .unwrap_or_else(|| EvaluationLedger::new(EvaluationBudget::default())),
        cap: options.max_evaluations,
    };
    let initial_rng_state = (rng as &dyn std::any::Any)
        .downcast_ref::<ChaCha8Rng>()
        .cloned();
    let extra = sample_box(bounds, options.initial_evaluations - initial.nrows(), rng)?;
    let proposals = concatenate![Axis(0), initial, extra];
    let mut points = projected_rows(&domain, bounds, proposals, None)?;
    let Some(Observations {
        mut values,
        mut residuals,
    }) = budget.observe(problem, points.view(), options, None)?
    else {
        return Ok(MultiobjectiveBayesianResult {
            pareto_designs: Array2::zeros((0, bounds.dimension())),
            pareto_objectives: Array2::zeros((0, 0)),
            status: OptimizationStatus::MaxEvaluations,
            solver_status: OptimizationStatus::MaxEvaluations,
            success: false,
            feasible: None,
            budget_exhausted: true,
            qualification_available: false,
            constraint_violation: None,
            message: "The budget denied the initial observation batch.".into(),
            n_iterations: 0,
            counts: budget.counts(0),
            elapsed_seconds: started.elapsed().as_secs_f64(),
            history: Vec::new(),
            final_population_objectives: Array2::zeros((points.nrows(), 0)),
            final_population: points,
            final_population_constraints: None,
            initial_rng_state,
            hypervolume_reference_point: None,
            final_hypervolume: None,
            model_fits: 0,
            acquisition_rows: 0,
        });
    };
    let tolerances = problem.constraints.as_ref().map_or_else(
        || ConstraintTolerances::uniform(0, 0, 0.0),
        |c| Ok(c.tolerances.clone()),
    )?;
    let reference = options
        .hypervolume_reference_point
        .clone()
        .or_else(|| initial_reference(&values));
    let mut archive = Archive::from_observations(&values, &residuals, &tolerances)?;
    let mut history = VecDeque::new();
    let mut work = Work::default();
    let mut stall = 0;
    let (solver_status, mut message) = 'search: {
        let Some(reference) = reference.as_ref() else {
            break 'search (
                OptimizationStatus::NumericalError,
                String::from("No finite reference exceeds every initial objective."),
            );
        };
        for iteration in 1..=options.max_iterations {
            if budget.depleted() {
                break 'search (
                    OptimizationStatus::MaxEvaluations,
                    "No evaluation rows remain for a new design.".into(),
                );
            }
            let mut proposals = sample_box(bounds, options.trial_batch_size, rng)?;
            if options.trial_batch_size >= 3 {
                proposals
                    .row_mut(options.trial_batch_size - 2)
                    .assign(bounds.lower());
                proposals
                    .row_mut(options.trial_batch_size - 1)
                    .assign(bounds.upper());
            }
            let trials = projected_rows(&domain, bounds, proposals, Some(&points))?;
            if trials.nrows() == 0 {
                break 'search (
                    OptimizationStatus::NoFeasibleStep,
                    "The projected trial set contained no new design.".into(),
                );
            }

            // Refit on every observation. ParEGO changes the response at each step.
            let search = match work.acquire(
                (&points, &values),
                &archive,
                &trials,
                reference,
                options,
                rng,
            ) {
                Ok(search) => search,
                Err(error) => {
                    break 'search (
                        OptimizationStatus::NumericalError,
                        format!("Acquisition search failed. {error}"),
                    );
                }
            };
            let mut best = 0;
            for i in 1..search.scores.len() {
                if search.scores[i] > search.scores[best] {
                    best = i;
                }
            }
            let candidate = trials.select(Axis(0), &[best]);
            let Some(Observations {
                values: observed,
                residuals: checks,
            }) = budget.observe(problem, candidate.view(), options, Some(values.ncols()))?
            else {
                break 'search (
                    OptimizationStatus::MaxEvaluations,
                    "The budget denied the next observation.".into(),
                );
            };
            points
                .push_row(candidate.row(0))
                .expect("candidate has the design width");
            values
                .push_row(observed.row(0))
                .expect("objective width was checked");
            residuals.extend(checks);
            let previous = archive;
            archive = Archive::from_observations(&values, &residuals, &tolerances)?;
            let change = archive.change(&previous);
            stall = if change == 0.0 { stall + 1 } else { 0 };
            let record = MultiobjectiveBayesianIteration {
                iteration,
                counts: budget.counts(work.searches),
                front_change: change,
                stall_iterations: stall,
                offspring: candidate,
                offspring_objectives: observed,
                population: points.clone(),
                population_objectives: values.clone(),
                population_violations: archive.violations.clone(),
                nondominated: archive.mask.clone(),
                pareto_designs: points.select(Axis(0), &archive.indices),
                pareto_objectives: archive.objectives.clone(),
                hypervolume: pareto_hypervolume(archive.objectives.view(), reference.view())?,
                acquisition: options.acquisition,
                weights: search.weights,
                trial_points: trials,
                predicted_improvement: search.scores,
                log_marginal_likelihoods: Array1::from_iter(
                    search
                        .models
                        .iter()
                        .map(GaussianProcess::log_marginal_likelihood),
                ),
                surrogates: if options.retain_surrogates {
                    search.models
                } else {
                    Vec::new()
                },
                training_sample_count: points.nrows() - 1,
                elapsed_seconds: started.elapsed().as_secs_f64(),
            };
            crate::results::retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |row| row.iteration,
            );
            if progress
                .as_mut()
                .is_some_and(|callback| callback(&history[history.len() - 1]))
            {
                break 'search (OptimizationStatus::Stopped, "Stopped by callback.".into());
            }
        }
        (
            OptimizationStatus::MaxIterations,
            "Maximum acquisition iterations reached.".into(),
        )
    };

    // Preserve the residuals of the search, even if a fresh check rejects a row.
    let mut status = solver_status;
    let mut qualified = true;
    let mut violation = None;
    let mut designs = points.select(Axis(0), &archive.indices);
    let mut front = archive.objectives;
    if designs.nrows() > 0 {
        let checked = if problem.verify_final_archive {
            budget.constraints(problem, designs.view())?
        } else {
            Some(
                archive
                    .indices
                    .iter()
                    .map(|&i| residuals[i].clone())
                    .collect(),
            )
        };
        if let Some(checked) = checked {
            let mut valid = Vec::new();
            for (i, row) in checked.iter().enumerate() {
                if row.feasible(&tolerances)? && domain.contains(designs.row(i), bounds) {
                    valid.push(i);
                    violation = Some(row.violation().max(violation.unwrap_or(0.0)));
                }
            }
            designs = designs.select(Axis(0), &valid);
            front = front.select(Axis(0), &valid);
        } else {
            qualified = false;
            status = OptimizationStatus::MaxEvaluations;
            message.push_str(" The budget denied the final archive check.");
        }
    }
    if budget.ledger.exhausted() {
        status = OptimizationStatus::MaxEvaluations;
    }
    let final_hypervolume = match &reference {
        Some(reference) if qualified => pareto_hypervolume(front.view(), reference.view())?,
        _ => None,
    };
    Ok(MultiobjectiveBayesianResult {
        status,
        solver_status,
        success: false,
        feasible: qualified.then_some(designs.nrows() > 0),
        budget_exhausted: matches!(
            status,
            OptimizationStatus::MaxIterations | OptimizationStatus::MaxEvaluations
        ),
        qualification_available: qualified,
        constraint_violation: violation,
        message,
        n_iterations: history.back().map_or(0, |row| row.iteration),
        counts: budget.counts(work.searches),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: history.into(),
        pareto_designs: designs,
        pareto_objectives: front,
        final_population: points,
        final_population_objectives: values,
        final_population_constraints: Some(residuals),
        initial_rng_state,
        hypervolume_reference_point: reference,
        final_hypervolume,
        model_fits: work.model_fits,
        acquisition_rows: work.acquisition_rows,
    })
}

#[cfg(test)]
#[path = "../tests/unit/multiobjective_bayesian_optimization.rs"]
mod tests;
