//! Options and evidence for sampled box solution space optimization (SSO).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::model_work::{ModelWorkSummary, PartialEvaluation};
use designopt_core::{
    DeficitScore, DeficitScoringPolicy, DesignBox, DesignEvaluation, DesignOptError, Result,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::RngCore;
use serde::{Deserialize, Serialize};

/// Combine performance satisfaction and physical feasibility into acceptable/useful labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RequirementSpace {
    /// Accept good performance. Every design is useful.
    Omega0,
    /// Accept good performance and physical feasibility. Every design is useful.
    Omega1,
    /// Accept good performance. Physically feasible designs are useful.
    #[default]
    Omega2,
    /// Accept good performance or physical infeasibility. Physically feasible designs are useful.
    Omega3,
}

/// Select how many order/anchor groups greedy trimming examines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TrimmingPasses {
    /// Examine each order without a protected anchor.
    Single,
    /// Also examine each initially viable anchor. This remains a greedy search.
    #[default]
    Full,
    /// Stop when one anchor group collectively retains all initially viable anchors.
    Reduced,
}

/// Order requested exclusions by their performance score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TrimmingOrderMode {
    /// Stable ascending scores.
    LowToHigh,
    /// Stable descending scores. Equal scores retain their original order.
    HighToLow,
    /// Examine ascending and descending scores independently.
    #[default]
    Both,
    /// Shuffle exclusions with the run's explicit generator.
    Random,
}

/// Remove unsupported faces while preserving the selected useful sample set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LeannessPolicy {
    /// Apply after each successful trim and once at the end.
    #[default]
    Always,
    /// Apply only at the end.
    EndOnly,
    /// Retain every face selected by trimming.
    Never,
}

/// Select the heuristic relating sampled purity to the next growth rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GrowthAdaptation {
    /// Use the direct purity/target ratio.
    Linear,
    /// Use accepted-to-rejected volume ratios and an effective dimensional exponent.
    #[default]
    Volume,
    /// Use the rejected-fraction ratio and the same dimensional exponent.
    VolumeConservative,
}

/// Name the exploration or consolidation part of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizationPhase {
    /// Grow, evaluate, and trim.
    Exploration,
    /// Evaluate and trim without growth.
    Consolidation,
}

/// Explain termination without certifying unsampled feasibility or global optimality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SsoTerminationReason {
    /// The configured iteration schedule ended.
    IterationLimit,
    /// A complete next evaluation batch would exceed a configured row budget.
    EvaluationLimit,
    /// The configured sampled phase convergence condition was satisfied.
    Converged,
    /// No iteration was requested.
    NotRun,
    /// At least one trimming search did not complete before its pass cap.
    WorkLimit,
    /// A consolidation sample lacked acceptable, useful, or jointly viable evidence.
    InvalidConsolidationSample,
    /// A progress callback requested termination.
    Stopped,
}

/// Controls for a finite, greedy trimming search on finite samples.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrimOptions {
    /// Interpolate from a viable coordinate toward the rejected coordinate, in [0, 1].
    pub slack: f64,
    /// Order/anchor search policy. Full is the thorough default.
    pub passes: TrimmingPasses,
    /// Positive pass cap. None examines every configured pass.
    pub maximum_passes: Option<usize>,
}

impl Default for TrimOptions {
    /// Return slack 0.5, full anchor search, and no pass cap.
    fn default() -> Self {
        Self {
            slack: 0.5,
            passes: TrimmingPasses::Full,
            maximum_passes: None,
        }
    }
}

impl TrimOptions {
    /// Check finite slack in [0, 1] and a positive optional pass cap.
    pub fn validate(&self) -> Result<()> {
        if !self.slack.is_finite()
            || !(0.0..=1.0).contains(&self.slack)
            || self.maximum_passes == Some(0)
        {
            return Err(DesignOptError::InvalidInput(
                "trimming needs slack in [0, 1] and a positive optional pass cap".into(),
            ));
        }
        Ok(())
    }
}

/// Selected box and measured search evidence. Residual exclusions can remain on inclusive boundaries.
#[derive(Debug, Clone, Serialize)]
pub struct TrimResult {
    /// Selected geometry, contained in the input box.
    pub candidate_box: DesignBox,
    /// Finite nonnegative measure of the selected geometry and viable fraction.
    pub measure: f64,
    /// Logical order/anchor passes, including exact duplicate passes.
    pub passes_completed: usize,
    /// Whether the configured search ended without the pass cap cutting it short.
    pub search_complete: bool,
    /// Number of distinct requested exclusions still inside the selected box.
    pub residual_exclusions: usize,
}

/// Per-row scores and labels. Labels derive from deficits, not score signs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignLabels {
    /// Performance ranking score per row.
    pub score: Array1<f64>,
    /// Every performance deficit is nonpositive.
    pub is_good_performance: Array1<bool>,
    /// Every physical deficit is nonpositive.
    pub is_physically_feasible: Array1<bool>,
    /// Acceptance under the selected requirement space.
    pub is_acceptable: Array1<bool>,
    /// Usefulness under the selected requirement space.
    pub is_useful: Array1<bool>,
}

/// Sampling, growth, trimming, stopping, and diagnostic retention settings.
/// Defaults match the Python box workflow where the corresponding native option exists.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoxSsoOptions {
    /// Boolean performance/physical-feasibility combination.
    pub requirement_space: RequirementSpace,
    /// Performance ranking policy. Labels remain deficit-derived.
    pub performance_scoring: DeficitScoringPolicy,
    /// Physical-feasibility ranking policy.
    pub physical_scoring: DeficitScoringPolicy,
    /// Positive finite scalar or per-performance-requirement ranking weights.
    pub performance_weights: Option<Array1<f64>>,
    /// Positive finite scalar or per-physical-requirement ranking weights.
    pub physical_weights: Option<Array1<f64>>,
    /// Base positive sample count per iteration.
    pub number_samples: usize,
    /// Optional exploration schedule. Its final entry repeats. Empty uses number_samples.
    pub exploration_samples: Vec<usize>,
    /// Optional consolidation schedule. Its final entry repeats. Empty uses number_samples.
    pub consolidation_samples: Vec<usize>,
    /// Total iteration allocation when phase limits and evaluation budgets are absent. Default 40.
    pub maximum_iterations: Option<usize>,
    /// Optional explicit exploration limit.
    pub maximum_exploration_iterations: Option<usize>,
    /// Optional explicit consolidation limit.
    pub maximum_consolidation_iterations: Option<usize>,
    /// Whole-batch logical row budget over the run.
    pub maximum_function_evaluations: Option<usize>,
    /// Additional exploration row cap.
    pub maximum_exploration_evaluations: Option<usize>,
    /// Additional consolidation row cap.
    pub maximum_consolidation_evaluations: Option<usize>,
    /// Initial face motion as a fraction of domain side length.
    pub growth_rate: f64,
    /// Adapt from prior purity and growth evidence.
    pub adaptive_growth: bool,
    /// Leave the growth rate unchanged after a fully acceptable sample.
    pub do_not_adapt_on_full_purity: bool,
    /// Smallest adapted growth rate.
    pub minimum_growth_rate: f64,
    /// Largest adapted growth rate.
    pub maximum_growth_rate: f64,
    /// Lower purity clipping endpoint for adaptation.
    pub minimum_purity_for_adaptation: f64,
    /// Upper purity clipping endpoint for adaptation.
    pub maximum_purity_for_adaptation: f64,
    /// Lower multiplier clip.
    pub minimum_growth_factor: f64,
    /// Upper multiplier clip.
    pub maximum_growth_factor: f64,
    /// Desired acceptable fraction in (0, 1].
    pub target_accepted_fraction: f64,
    /// Exploration samples below this purity roll back when adaptation is enabled.
    pub minimum_purity_reset: f64,
    /// Growth response policy.
    pub growth_adaptation: GrowthAdaptation,
    /// Relative endpoint tolerance for nonfixed exploration convergence.
    pub exploration_geometry_tolerance: f64,
    /// Sampled acceptable fraction required for exploration convergence.
    pub exploration_purity: f64,
    /// Sampled acceptable fraction required for consolidation convergence.
    pub consolidation_purity: f64,
    /// Disable purity/geometry convergence stops in exploration.
    pub fixed_exploration_iterations: bool,
    /// Disable purity convergence stops in consolidation.
    pub fixed_consolidation_iterations: bool,
    /// Rejected-sample ordering strategy.
    pub trimming_order: TrimmingOrderMode,
    /// Interpolation, pass policy, and optional cap.
    pub trimming: TrimOptions,
    /// Unsupported-edge removal policy.
    pub apply_leanness: LeannessPolicy,
    /// Retain iteration metrics. Counts remain available when false.
    pub retain_history: bool,
    /// Retain copied sample arrays in each retained record.
    pub save_evaluated_samples: bool,
    /// Retain evaluation records in each retained iteration.
    pub save_evaluation: bool,
    /// Retain all labels and scores in each retained iteration.
    pub save_labels: bool,
    /// Retain pre-trim box snapshots.
    pub save_candidate_box_before_trim: bool,
    /// Retain post-trim box snapshots.
    pub save_candidate_box_after_trim: bool,
}

impl Default for BoxSsoOptions {
    /// Configure 40 total iterations, 100 samples, adaptive growth, and full trimming.
    fn default() -> Self {
        Self {
            requirement_space: RequirementSpace::Omega2,
            performance_scoring: DeficitScoringPolicy::default(),
            physical_scoring: DeficitScoringPolicy::default(),
            performance_weights: None,
            physical_weights: None,
            number_samples: 100,
            exploration_samples: vec![],
            consolidation_samples: vec![],
            maximum_iterations: None,
            maximum_exploration_iterations: None,
            maximum_consolidation_iterations: None,
            maximum_function_evaluations: None,
            maximum_exploration_evaluations: None,
            maximum_consolidation_evaluations: None,
            growth_rate: 0.1,
            adaptive_growth: true,
            do_not_adapt_on_full_purity: true,
            minimum_growth_rate: 0.0,
            maximum_growth_rate: 0.2,
            minimum_purity_for_adaptation: 0.001,
            maximum_purity_for_adaptation: 0.999,
            minimum_growth_factor: 0.2,
            maximum_growth_factor: 1.5,
            target_accepted_fraction: 0.7,
            minimum_purity_reset: 0.15,
            growth_adaptation: GrowthAdaptation::Volume,
            exploration_geometry_tolerance: 0.01,
            exploration_purity: 0.95,
            consolidation_purity: 1.0,
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            trimming_order: TrimmingOrderMode::Both,
            trimming: TrimOptions::default(),
            apply_leanness: LeannessPolicy::Always,
            retain_history: true,
            save_evaluated_samples: false,
            save_evaluation: false,
            save_labels: false,
            save_candidate_box_before_trim: false,
            save_candidate_box_after_trim: false,
        }
    }
}

impl BoxSsoOptions {
    /// Check schedules, interpolation controls, finite rates, and ordered fraction bounds.
    pub fn validate(&self) -> Result<()> {
        self.trimming.validate()?;
        if self
            .performance_weights
            .iter()
            .chain(self.physical_weights.iter())
            .flat_map(|values| values.iter())
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "ranking weights must be finite and positive".into(),
            ));
        }
        if self.number_samples == 0
            || self.exploration_samples.contains(&0)
            || self.consolidation_samples.contains(&0)
        {
            return Err(DesignOptError::InvalidInput(
                "sample schedules must contain positive counts".into(),
            ));
        }
        let fractions = [
            self.minimum_purity_for_adaptation,
            self.maximum_purity_for_adaptation,
            self.minimum_purity_reset,
            self.exploration_purity,
            self.consolidation_purity,
        ];
        if fractions
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            || self.minimum_purity_for_adaptation >= self.maximum_purity_for_adaptation
            || self.maximum_purity_for_adaptation >= 1.0
            || !self.target_accepted_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.target_accepted_fraction)
            || self.target_accepted_fraction == 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "invalid purity or target fractions".into(),
            ));
        }
        let nonnegative = [
            self.growth_rate,
            self.minimum_growth_rate,
            self.maximum_growth_rate,
            self.minimum_growth_factor,
            self.maximum_growth_factor,
            self.exploration_geometry_tolerance,
        ];
        if nonnegative.iter().any(|v| !v.is_finite() || *v < 0.0)
            || self.minimum_growth_rate > self.maximum_growth_rate
            || self.minimum_growth_factor > self.maximum_growth_factor
        {
            return Err(DesignOptError::InvalidInput(
                "growth rates, factors and tolerances must be finite and ordered".into(),
            ));
        }
        Ok(())
    }

    /// Resolve a positive count for a zero-based phase iteration, repeating the final schedule entry.
    pub fn sample_count(&self, phase: OptimizationPhase, iteration: usize) -> usize {
        let sequence = match phase {
            OptimizationPhase::Exploration => &self.exploration_samples,
            OptimizationPhase::Consolidation => &self.consolidation_samples,
        };
        if sequence.is_empty() {
            self.number_samples
        } else {
            sequence[iteration.min(sequence.len() - 1)]
        }
    }

    /// Allocate missing phase limits from a row budget, or from the total iteration limit.
    /// Explicit limits for both phases take precedence. Whole batches remain subject to all caps.
    pub fn phase_iterations(&self) -> Result<(usize, usize)> {
        self.validate()?;
        let (exploration, consolidation) = (
            self.maximum_exploration_iterations,
            self.maximum_consolidation_iterations,
        );
        if let (Some(a), Some(b)) = (exploration, consolidation) {
            return Ok((a, b));
        }
        if let Some(budget) = self.maximum_function_evaluations {
            return Ok(match (exploration, consolidation) {
                (None, None) => (
                    self.iterations_in_budget(OptimizationPhase::Exploration, budget / 2),
                    self.iterations_in_budget(
                        OptimizationPhase::Consolidation,
                        budget - budget / 2,
                    ),
                ),
                (Some(a), None) => (
                    a,
                    self.iterations_in_budget(
                        OptimizationPhase::Consolidation,
                        budget
                            .saturating_sub(self.scheduled_rows(OptimizationPhase::Exploration, a)),
                    ),
                ),
                (None, Some(b)) => (
                    self.iterations_in_budget(
                        OptimizationPhase::Exploration,
                        budget.saturating_sub(
                            self.scheduled_rows(OptimizationPhase::Consolidation, b),
                        ),
                    ),
                    b,
                ),
                _ => unreachable!(),
            });
        }
        let total = self.maximum_iterations.unwrap_or(40);
        Ok(match (exploration, consolidation) {
            (None, None) => (total / 2, total - total / 2),
            (Some(a), None) => (a, total.saturating_sub(a)),
            (None, Some(b)) => (total.saturating_sub(b), b),
            _ => unreachable!(),
        })
    }

    /// Sum a phase schedule with saturating arithmetic for allocation only.
    fn scheduled_rows(&self, phase: OptimizationPhase, iterations: usize) -> usize {
        let schedule = match phase {
            OptimizationPhase::Exploration => &self.exploration_samples,
            OptimizationPhase::Consolidation => &self.consolidation_samples,
        };
        if schedule.is_empty() {
            return iterations.saturating_mul(self.number_samples);
        }
        let explicit = iterations.min(schedule.len());
        schedule[..explicit]
            .iter()
            .fold(0usize, |a, b| a.saturating_add(*b))
            .saturating_add(
                iterations
                    .saturating_sub(explicit)
                    .saturating_mul(*schedule.last().unwrap()),
            )
    }

    /// Count complete scheduled batches in a budget without iterating repeated tails.
    fn iterations_in_budget(&self, phase: OptimizationPhase, mut budget: usize) -> usize {
        let schedule = match phase {
            OptimizationPhase::Exploration => &self.exploration_samples,
            OptimizationPhase::Consolidation => &self.consolidation_samples,
        };
        if schedule.is_empty() {
            return budget / self.number_samples;
        }
        for (index, count) in schedule.iter().enumerate() {
            if budget < *count {
                return index;
            }
            budget -= count;
        }
        schedule
            .len()
            .saturating_add(budget / schedule.last().unwrap())
    }
}

/// Measured seconds for the defining stages of one iteration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IterationTimings {
    /// Sampling elapsed seconds.
    pub generate: f64,
    /// Evaluator elapsed seconds.
    pub evaluate: f64,
    /// Label construction elapsed seconds.
    pub label: f64,
    /// Trimming and optional leanness elapsed seconds.
    pub trim: f64,
    /// Full iteration elapsed seconds.
    pub total: f64,
}

/// One completed sample/trim iteration with optional copied diagnostic arrays.
#[derive(Debug, Clone, Serialize)]
pub struct BoxIterationRecord {
    /// One-based iteration number within its phase.
    pub iteration: usize,
    /// Exploration or consolidation.
    pub phase: OptimizationPhase,
    /// Actual evaluated design rows in this iteration.
    pub number_samples: usize,
    /// Sampled acceptable count.
    pub number_acceptable: usize,
    /// Sampled useful count.
    pub number_useful: usize,
    /// Sampled jointly acceptable and useful count.
    pub number_joint: usize,
    /// Acceptable count divided by sample count.
    pub purity: f64,
    /// Exploration rate, or None during consolidation.
    pub growth_rate: Option<f64>,
    /// Whether prior geometry was retained after an unsuitable sample.
    pub rolled_back: bool,
    /// Pre-trim weighted geometric measure.
    pub measure_before: f64,
    /// Post-trim weighted geometric measure, or prior measure on rollback.
    pub measure_after: f64,
    /// Stage elapsed times.
    pub timings: IterationTimings,
    /// Optional independent pre-trim geometry.
    pub candidate_box_before_trim: Option<DesignBox>,
    /// Optional independent post-trim geometry.
    pub candidate_box_after_trim: Option<DesignBox>,
    /// Optional sampled design matrix.
    pub samples: Option<Array2<f64>>,
    /// Optional evaluator output.
    pub evaluation: Option<DesignEvaluation>,
    /// Optional row labels and scores.
    pub labels: Option<DesignLabels>,
    /// Actual trimming evidence; absent for rollback or a purity-satisfied consolidation step.
    pub trimming: Option<TrimResult>,
}

/// Reproducibility information available for the seeded entry point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomProvenance {
    /// Explicit generator algorithm. Native seeds do not imply NumPy sample equality.
    pub algorithm: String,
    /// Initial seed before any run draw.
    pub seed: u64,
}

/// Candidate geometry and run evidence. No field certifies feasibility at unsampled designs.
#[derive(Debug, Clone, Serialize)]
pub struct BoxOptimizationResult {
    /// Initial box copied before growth.
    pub initial_design: DesignBox,
    /// Bounding domain of the run.
    pub design_space: DesignBox,
    /// Retained final candidate.
    pub candidate_box: DesignBox,
    /// Effective options copied before the run.
    pub options: BoxSsoOptions,
    /// Optional retained metrics and selected diagnostic arrays.
    pub iterations: Vec<BoxIterationRecord>,
    /// Actual completed sample batches, independent of retention.
    pub n_iterations: usize,
    /// Completed logical evaluator rows, independent of retention. Leaf work is reported separately.
    pub evaluated_rows: usize,
    /// Actual evaluator calls.
    pub evaluation_batches: usize,
    /// Logical reason for termination.
    pub termination_reason: SsoTerminationReason,
    /// Final geometric measure with useful fraction one.
    pub final_measure: f64,
    /// Full elapsed wall time in seconds.
    pub elapsed_seconds: f64,
    /// Seed and algorithm when the seeded entry point owns the generator; otherwise None.
    pub random_provenance: Option<RandomProvenance>,
    /// Actual leaf-row work for the contextual entry point. None means it was not tracked.
    pub model_work: Option<ModelWorkSummary>,
    /// Partial composite evidence retained when an actual-model-work cap stops a batch.
    pub partial_evaluation: Vec<PartialEvaluation>,
}

/// Custom finite nonnegative box measure from geometry and a useful fraction in [0, 1].
pub type BoxMeasure<'a> = dyn Fn(&DesignBox, f64) -> Result<f64> + 'a;

/// Callback invoked after each completed iteration. True requests a normal stopped outcome.
pub type BoxProgress<'a> = dyn FnMut(&BoxIterationRecord) -> bool + 'a;

/// Draw finite rows inside a supplied box using the optimizer's explicit generator.
pub trait BoxSampler {
    /// Return exactly count design rows with one column per box coordinate.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Array2<f64>>;
}

impl<F> BoxSampler for F
where
    F: FnMut(&DesignBox, usize, &mut dyn RngCore) -> Result<Array2<f64>>,
{
    /// Invoke the mutable sampler closure with the current box, requested count, and run generator.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Array2<f64>> {
        self(bounds, count, rng)
    }
}

/// Replace geometric trimming while preserving containment, pass-cap, and residual evidence contracts.
pub trait BoxTrimmer {
    /// Select a contained box from finite samples, viable rows and removal orders under checked controls.
    fn trim(
        &mut self,
        samples: ArrayView2<'_, f64>,
        viable: ArrayView1<'_, bool>,
        orders: &[Vec<usize>],
        candidate: &DesignBox,
        options: &TrimOptions,
        measure: &BoxMeasure<'_>,
    ) -> Result<TrimResult>;
}

/// Custom growth multiplier from clipped purity, target, dimension, and accepted added-volume fraction.
/// A nonfinite added-volume fraction means that volume evidence is unavailable.
pub type BoxGrowthAdaptation<'a> = dyn FnMut(f64, f64, usize, f64) -> Result<f64> + 'a;

/// Optional mutable score callbacks for each deficit group. Missing callbacks use built-in policies.
/// Ranking never changes satisfaction labels, which depend only on the original deficits.
#[derive(Default)]
pub struct LabelScorers<'a> {
    /// Rank satisfying performance rows. Inactive requirements arrive as NaN.
    pub performance_good: Option<&'a mut dyn DeficitScore>,
    /// Rank finite violating performance rows. Rejection bypasses this callback.
    pub performance_bad: Option<&'a mut dyn DeficitScore>,
    /// Rank satisfying physical rows. This does not change physical feasibility.
    pub physical_good: Option<&'a mut dyn DeficitScore>,
    /// Rank finite violating physical rows. This does not change physical feasibility.
    pub physical_bad: Option<&'a mut dyn DeficitScore>,
}

/// Return complete permutations of the selected exclusion rows, using local zero-based indices.
/// Each inner vector is one removal order. An empty result requests no trimming passes.
pub trait BoxOrdering {
    /// Receive finite or positive-infinity selected scores and return validated local permutations.
    fn order(&mut self, scores: ArrayView1<'_, f64>) -> Result<Vec<Vec<usize>>>;
}

impl<F> BoxOrdering for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Vec<Vec<usize>>>,
{
    /// Invoke the mutable ordering closure for the selected exclusion scores.
    fn order(&mut self, scores: ArrayView1<'_, f64>) -> Result<Vec<Vec<usize>>> {
        self(scores)
    }
}

/// Optional native strategy callbacks. Missing controls select built-in behavior.
#[derive(Default)]
pub struct BoxSsoCallbacks<'a> {
    /// Replace usefulness-weighted volume with a checked custom measure.
    pub measure: Option<&'a BoxMeasure<'a>>,
    /// Observe every completed iteration even when history retention is disabled.
    pub progress: Option<&'a mut BoxProgress<'a>>,
    /// Optional sampler. Returned row count, dimensions, finiteness and containment are checked.
    pub sampler: Option<&'a mut dyn BoxSampler>,
    /// Optional trimmer. Returned geometry, measure, pass count and residual evidence are checked.
    pub trimmer: Option<&'a mut dyn BoxTrimmer>,
    /// Optional checked growth multiplier. Built-in rate and factor bounds still apply.
    pub growth_adaptation: Option<&'a mut BoxGrowthAdaptation<'a>>,
    /// Optional independent mutable good and bad ranking functions for each deficit group.
    pub scorers: LabelScorers<'a>,
    /// Optional complete local exclusion permutations for trimming and leanness.
    pub ordering: Option<&'a mut dyn BoxOrdering>,
}
