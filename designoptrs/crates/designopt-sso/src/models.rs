//! Options and evidence for sampled box solution space optimization (SSO).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_core::{
    DeficitScore, DeficitScoringPolicy, DesignBox, DesignEvaluation, DesignOptError,
    EvaluationMetadata, Result,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::RngCore;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Combine good performance and physical feasibility into the acceptable and useful labels.
///
/// An acceptable design counts toward purity. A useful design counts toward the measure of the candidate box.
/// Default: `Omega2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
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

/// Pass schedule of the greedy trimming search.
///
/// [`trim_box`](crate::trim_box) defines passes and anchors. More passes cost more measure calls and can
/// find a larger box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum TrimmingPasses {
    /// Run each removal order once, without an anchor.
    Single,
    /// Run each order without an anchor, then once more per anchor. This remains a greedy search.
    #[default]
    Full,
    /// As `Full`, but skip each anchor that the best pass of an earlier group (the unanchored group
    /// included) kept inside its box, and stop when every anchor is covered. Fewer passes than `Full`,
    /// so the box can be smaller.
    Reduced,
}

/// Removal order of the rows that trimming or leanness excludes, from their performance scores.
///
/// [`trimming_order`](crate::trimming_order) builds the orders. Score sorts are stable: equal scores keep
/// their row order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum TrimmingOrderMode {
    /// Lowest score first.
    ScoreAscending,
    /// Highest score first.
    ScoreDescending,
    /// Two orders: ascending and descending. Trimming runs its passes for each.
    #[default]
    ScoreAscendingThenDescending,
    /// One random permutation, drawn from the run generator.
    Random,
}

/// When a box run applies leanness ([`make_box_lean`](crate::make_box_lean)).
///
/// Leanness removes box space that no useful row supports, and keeps each useful row that the box holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LeannessPolicy {
    /// Apply after each successful trim and once at the end.
    #[default]
    Always,
    /// Apply only at the end.
    EndOnly,
    /// Never apply leanness. The accepted box is the trimmed box.
    Never,
}

/// Heuristic that turns the sampled purity into the next growth rate.
///
/// [`growth_rate_multiplier`](crate::growth_rate_multiplier) gives the formulas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum GrowthAdaptation {
    /// The ratio of purity to target.
    Linear,
    /// The accepted-to-rejected volume ratio against the target ratio, with an effective dimensional
    /// exponent.
    #[default]
    Volume,
    /// The rejected-fraction ratio only, with the same exponent.
    VolumeConservative,
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
designopt_core::choice_deserialize!(RequirementSpace);

impl RequirementSpace {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 4] = [Self::Omega0, Self::Omega1, Self::Omega2, Self::Omega3];

    /// Return the name of the choice: `Omega0`, `Omega1`, `Omega2`, or `Omega3`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Omega0 => "Omega0",
            Self::Omega1 => "Omega1",
            Self::Omega2 => "Omega2",
            Self::Omega3 => "Omega3",
        }
    }

    /// Parse a name of [`as_str`](Self::as_str) under the rule of [`designopt_core::choice_names`].
    /// Return `None` for an unsupported name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["Omega0", "Omega1", "Omega2", "Omega3"]) {
            Some("Omega0") => Some(Self::Omega0),
            Some("Omega1") => Some(Self::Omega1),
            Some("Omega2") => Some(Self::Omega2),
            Some("Omega3") => Some(Self::Omega3),
            _ => None,
        }
    }
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
designopt_core::choice_deserialize!(TrimmingPasses);

impl TrimmingPasses {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 3] = [Self::Single, Self::Full, Self::Reduced];

    /// Return the name of the choice: `single`, `full`, or `reduced`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Full => "full",
            Self::Reduced => "reduced",
        }
    }

    /// Parse a name of [`as_str`](Self::as_str) under the rule of [`designopt_core::choice_names`].
    /// Return `None` for an unsupported name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["single", "full", "reduced"]) {
            Some("single") => Some(Self::Single),
            Some("full") => Some(Self::Full),
            Some("reduced") => Some(Self::Reduced),
            _ => None,
        }
    }
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
designopt_core::choice_deserialize!(TrimmingOrderMode);

impl TrimmingOrderMode {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 4] = [
        Self::ScoreAscending,
        Self::ScoreDescending,
        Self::ScoreAscendingThenDescending,
        Self::Random,
    ];

    /// Return the name of the choice: `score-ascending`, `score-descending`,
    /// `score-ascending-then-descending`, or `random`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScoreAscending => "score-ascending",
            Self::ScoreDescending => "score-descending",
            Self::ScoreAscendingThenDescending => "score-ascending-then-descending",
            Self::Random => "random",
        }
    }

    /// Parse a name of [`as_str`](Self::as_str) under the rule of [`designopt_core::choice_names`].
    /// Return `None` for an unsupported name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(
            name,
            [
                "score-ascending",
                "score-descending",
                "score-ascending-then-descending",
                "random"
            ]
        ) {
            Some("score-ascending") => Some(Self::ScoreAscending),
            Some("score-descending") => Some(Self::ScoreDescending),
            Some("score-ascending-then-descending") => Some(Self::ScoreAscendingThenDescending),
            Some("random") => Some(Self::Random),
            _ => None,
        }
    }
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
designopt_core::choice_deserialize!(LeannessPolicy);

impl LeannessPolicy {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 3] = [Self::Always, Self::EndOnly, Self::Never];

    /// Return the name of the choice: `always`, `end-only`, or `never`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::EndOnly => "end-only",
            Self::Never => "never",
        }
    }

    /// Parse a name of [`as_str`](Self::as_str) under the rule of [`designopt_core::choice_names`].
    /// Return `None` for an unsupported name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["always", "end-only", "never"]) {
            Some("always") => Some(Self::Always),
            Some("end-only") => Some(Self::EndOnly),
            Some("never") => Some(Self::Never),
            _ => None,
        }
    }
}

// Configuration files read the choice names under the choice-name rule; writing stays canonical.
designopt_core::choice_deserialize!(GrowthAdaptation);

impl GrowthAdaptation {
    /// Every choice, in declaration order.
    pub const ALL: [Self; 3] = [Self::Linear, Self::Volume, Self::VolumeConservative];

    /// Return the name of the choice: `linear`, `volume`, or `volume-conservative`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Volume => "volume",
            Self::VolumeConservative => "volume-conservative",
        }
    }

    /// Parse a name of [`as_str`](Self::as_str) under the rule of [`designopt_core::choice_names`].
    /// Return `None` for an unsupported name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["linear", "volume", "volume-conservative"]) {
            Some("linear") => Some(Self::Linear),
            Some("volume") => Some(Self::Volume),
            Some("volume-conservative") => Some(Self::VolumeConservative),
            _ => None,
        }
    }
}

/// Name the exploration or consolidation part of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OptimizationPhase {
    /// Grow, evaluate, and trim.
    Exploration,
    /// Evaluate and trim without growth.
    Consolidation,
}

impl OptimizationPhase {
    /// Return the phase name of records and archives: `exploration` or `consolidation`. It equals the
    /// serialized name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exploration => "exploration",
            Self::Consolidation => "consolidation",
        }
    }
}

/// Explain the highest-priority stopping fact without certifying continuous feasibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SsoTerminationReason {
    /// No full evaluator batch completed.
    NotRun,
    /// No accepted useful evaluated witness remains in the returned geometry, or consolidation was invalid.
    NoValidSample,
    /// The last evaluated consolidation batch met its purity target.
    ConsolidationComplete,
    /// Exploration converged and no consolidation phase was configured.
    ExplorationConverged,
    /// Model, sampler, or trimming work did not complete within its cap.
    WorkLimit,
    /// A required geometry calculation was unavailable.
    GeometryUnavailable,
    /// The last attempted exploration convergence comparison was unavailable.
    /// A diagnostic-only comparison under fixed iterations does not set this reason.
    GeometryIncomplete,
    /// The total evaluator row cap was reached or refused a batch.
    EvaluationLimit,
    /// The consolidation row cap was reached or refused a batch.
    ConsolidationEvaluationLimit,
    /// The exploration-only row cap was reached or refused a batch.
    ExplorationEvaluationLimit,
    /// No higher-priority stopping fact applies.
    IterationLimit,
    /// The progress callback returned `true` and stopped the run.
    Stopped,
}

/// Explain the next exploration rate after the current sampled outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GrowthRateUpdate {
    /// The caller disabled adaptation.
    NotAdaptive,
    /// The sample was unsuitable for trimming, so the run kept the prior box and reduced the next rate
    /// before any purity bypass: the rate times
    /// `min(0.5, minimum_growth_factor)`, or times 0.5 when that factor is zero, clipped to the rate bounds.
    ReducedAfterRollback,
    /// Positive measured growth allowed the configured policy to run.
    Adapted,
    /// Full purity bypassed the policy.
    SkippedFullPurity,
    /// Growth size was unavailable.
    SkippedUnavailableMeasure,
    /// Growth did not increase the measured size.
    SkippedNoMeasuredIncrease,
}

/// Work counts and independent run facts of one solution space optimization (SSO) run.
///
/// An evaluated batch is a batch whose rows reached the evaluator. A batch that an evaluation cap or a work limit
/// stopped before evaluation is not an evaluated batch. A cap that is `None` is never exhausted. Box and component
/// results fill it, also when history retention is off.
///
/// The flags are independent facts. For example, a run with fixed consolidation iterations can meet the
/// consolidation purity in its last batch and exhaust its consolidation iterations at the same time. A run status
/// names one fact in a priority order, so `termination_reasons` can omit a fact that this record keeps: the
/// exploration cap names the run only without a consolidation phase, but `exploration_budget_exhausted` is set
/// whenever that cap was reached or refused a batch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct SsoOperationSummary {
    /// Evaluated design rows of the run.
    pub total_evaluations: usize,
    /// Evaluated design rows of exploration.
    pub exploration_evaluations: usize,
    /// Evaluated design rows of consolidation.
    pub consolidation_evaluations: usize,
    /// Evaluated batches of exploration.
    pub exploration_iterations: usize,
    /// Evaluated batches of consolidation.
    pub consolidation_iterations: usize,
    /// `total_evaluations` reached `maximum_function_evaluations`, or that cap refused a scheduled batch in either phase.
    /// Box and component runs test the total cap and the phase cap independently, so a batch that both caps refuse
    /// sets this flag and the flag of the phase cap.
    pub total_budget_exhausted: bool,
    /// `exploration_evaluations` reached `maximum_exploration_evaluations`, or that cap refused an exploration batch.
    pub exploration_budget_exhausted: bool,
    /// `consolidation_evaluations` reached `maximum_consolidation_evaluations`, or that cap refused a consolidation batch.
    pub consolidation_budget_exhausted: bool,
    /// The evaluated exploration batches reached the effective exploration limit. A zero limit counts as exhausted.
    pub exploration_iterations_exhausted: bool,
    /// The evaluated consolidation batches reached the effective consolidation limit. A zero limit counts as exhausted.
    pub consolidation_iterations_exhausted: bool,
    /// The last evaluated consolidation batch met `consolidation_purity`. False for an invalid batch and for a run
    /// without an evaluated consolidation batch.
    pub purity_satisfied: bool,
    /// Exploration stopped at its convergence criterion.
    ///
    /// Box and component runs record convergence before the progress callback. So a progress-callback stop in the
    /// iteration that met the criterion keeps the flag true, and the status stays `Stopped`.
    pub converged_exploration: bool,
    /// The purity test stopped consolidation early, which needs `fixed_consolidation_iterations = false`.
    /// A progress-callback stop follows the rule of `converged_exploration`.
    pub converged_consolidation: bool,
    /// The latest evaluated batch of either phase had no row that is both acceptable and useful. False for a run
    /// without an evaluated batch.
    pub last_batch_invalid: bool,
    /// A trimming search of an iteration stopped at a work limit: the pass cap `maximum_passes`, or, in a component
    /// search, a geometry work limit (status `WorkLimit`) of the trim or of the iteration leanness.
    ///
    /// A box search is incomplete only at the pass cap. The built-in component trimmer reports a pass cap that refused
    /// a further requested pass in `ComponentTrimResult::stopped_at_pass_cap`. A whole trimmer does not report it, so
    /// its incomplete search counts as stopped at the pass cap when it reports at least `maximum_passes` passes. A
    /// search that is incomplete only because of unavailable geometry does not set the flag; `GeometryUnavailable` in
    /// `termination_reasons` records that fact. Final leanness is not an iteration search, so it does not set the flag.
    pub trimming_search_incomplete: bool,
}

/// Accumulate stopping facts independently of optional history retention.
#[derive(Default)]
pub(crate) struct TerminationFacts {
    pub phase_rows: [usize; 2],
    /// Evaluated batches of each phase, counted right after the evaluator call.
    pub phase_iterations: [usize; 2],
    pub has_consolidation: bool,
    pub invalid_sample: bool,
    pub useful_witness: bool,
    pub consolidation_pure: bool,
    pub exploration_converged: bool,
    /// The purity test stopped consolidation early.
    pub consolidation_converged: bool,
    /// The latest evaluated batch had no acceptable and useful row, from the joint count of its count stage.
    pub last_batch_invalid: bool,
    /// A trimming search of an iteration stopped at a work limit (see `SsoOperationSummary`).
    pub trimming_search_incomplete: bool,
    pub geometry_incomplete: bool,
    pub work_stop: Option<SsoTerminationReason>,
    pub incomplete_trim: Option<SsoTerminationReason>,
    pub total_refused: bool,
    pub phase_refused: [bool; 2],
    pub stopped: bool,
}

impl TerminationFacts {
    /// Build the operation summary of the run from the accumulated facts, the row caps of the options, and
    /// the effective phase iteration limits (`phase_iterations`).
    ///
    /// A cap is exhausted when its rows reach it or when it refused a scheduled batch. Whole-batch admission
    /// can leave up to one batch minus one row of a cap unused, so the row count alone does not show the
    /// stop. A cap of `None` is never exhausted. A phase limit is exhausted when the evaluated batches of the
    /// phase reach it, so a zero limit is always exhausted.
    pub fn summary(
        &self,
        total_cap: Option<usize>,
        phase_caps: [Option<usize>; 2],
        phase_limits: (usize, usize),
    ) -> SsoOperationSummary {
        let total = self.phase_rows[0].saturating_add(self.phase_rows[1]);
        let exhausted = |cap: Option<usize>, rows: usize, refused: bool| {
            cap.is_some_and(|cap| refused || rows >= cap)
        };
        SsoOperationSummary {
            total_evaluations: total,
            exploration_evaluations: self.phase_rows[0],
            consolidation_evaluations: self.phase_rows[1],
            exploration_iterations: self.phase_iterations[0],
            consolidation_iterations: self.phase_iterations[1],
            total_budget_exhausted: exhausted(total_cap, total, self.total_refused),
            exploration_budget_exhausted: exhausted(
                phase_caps[0],
                self.phase_rows[0],
                self.phase_refused[0],
            ),
            consolidation_budget_exhausted: exhausted(
                phase_caps[1],
                self.phase_rows[1],
                self.phase_refused[1],
            ),
            exploration_iterations_exhausted: self.phase_iterations[0] >= phase_limits.0,
            consolidation_iterations_exhausted: self.phase_iterations[1] >= phase_limits.1,
            purity_satisfied: self.consolidation_pure,
            converged_exploration: self.exploration_converged,
            converged_consolidation: self.consolidation_converged,
            last_batch_invalid: self.last_batch_invalid,
            trimming_search_incomplete: self.trimming_search_incomplete,
        }
    }

    /// Return all applicable reasons in target priority using optional total and phase row caps.
    /// Counts include completed evaluator rows; refused batches contribute no evaluator rows.
    pub fn classify(
        &self,
        total_cap: Option<usize>,
        phase_caps: [Option<usize>; 2],
    ) -> Vec<SsoTerminationReason> {
        use SsoTerminationReason::*;
        let total = self.phase_rows[0].saturating_add(self.phase_rows[1]);
        let mut reasons = Vec::new();
        if self.stopped {
            reasons.push(Stopped);
        }
        if total == 0 {
            reasons.push(NotRun);
        }
        if self.invalid_sample || (total > 0 && !self.useful_witness) {
            reasons.push(NoValidSample);
        }
        if self.consolidation_pure {
            reasons.push(ConsolidationComplete);
        }
        if self.exploration_converged && !self.has_consolidation {
            reasons.push(ExplorationConverged);
        }
        for reason in [self.work_stop, self.incomplete_trim].into_iter().flatten() {
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        }
        if total_cap.is_some_and(|cap| self.total_refused || total >= cap) {
            reasons.push(EvaluationLimit);
        }
        if self.has_consolidation {
            if phase_caps[1].is_some_and(|cap| self.phase_refused[1] || self.phase_rows[1] >= cap) {
                reasons.push(ConsolidationEvaluationLimit);
            }
        } else if phase_caps[0]
            .is_some_and(|cap| self.phase_refused[0] || self.phase_rows[0] >= cap)
        {
            reasons.push(ExplorationEvaluationLimit);
        }
        if reasons.is_empty() {
            reasons.push(IterationLimit);
        }
        if self.geometry_incomplete {
            reasons.push(GeometryIncomplete);
        }
        reasons
    }

    /// Return the run status of nonempty classified reasons. Incomplete geometry replaces only a bare iteration limit.
    /// `classify` appends that reason, so the status is computed here.
    pub fn primary(reasons: &[SsoTerminationReason]) -> SsoTerminationReason {
        if reasons[0] == SsoTerminationReason::IterationLimit
            && reasons.contains(&SsoTerminationReason::GeometryIncomplete)
        {
            SsoTerminationReason::GeometryIncomplete
        } else {
            reasons[0]
        }
    }
}

/// Controls for a finite, greedy trimming search on finite samples.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrimOptions {
    /// Position of a cut between the viable coordinate (0) and the rejected coordinate (1), in `[0, 1]`.
    /// Default: `0.5`.
    pub slack: f64,
    /// Order and anchor search policy. Default: [`TrimmingPasses::Full`].
    pub passes: TrimmingPasses,
    /// Positive cap of examined passes. Default: `None`, which examines every configured pass.
    pub maximum_passes: Option<usize>,
    /// Threads for the anchored passes of [`TrimmingPasses::Full`]. Default: [`WorkerCount::ONE`], the
    /// serial search.
    ///
    /// The selected box and every reported count are the same for each worker count. More than one worker
    /// needs a measure that threads can share: the built-in measure, or
    /// [`trim_box_with_sync_measure`](crate::trim_box_with_sync_measure). A search below
    /// [`PARALLEL_BOX_WORK`](crate::PARALLEL_BOX_WORK) stays serial. Measured (release build, 3 coordinates,
    /// two orders, a loaded 12-thread computer): 1000 rows took 42 ms with one worker, 16 ms with four, and
    /// 12 ms with eight. The value is a run-time control, so it is not serialized.
    #[serde(skip)]
    pub workers: WorkerCount,
}

impl Default for TrimOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            slack: 0.5,
            passes: TrimmingPasses::Full,
            maximum_passes: None,
            workers: WorkerCount::ONE,
        }
    }
}

impl TrimOptions {
    /// Check the trimming controls.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `slack` is not finite or lies outside `[0, 1]`, or when `maximum_passes` is zero.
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
    /// Completed passes, including passes that reuse an identical earlier pass.
    pub passes_completed: usize,
    /// Whether the configured search ended without the pass cap cutting it short.
    pub search_complete: bool,
    /// Number of distinct requested exclusions still inside the selected box.
    pub residual_exclusions: usize,
    /// Zero-based rows of the trimming input that `residual_exclusions` counts, in ascending order: the requested
    /// exclusions (the rows named in any removal order) inside the selected box, with inclusive bounds. Its length
    /// equals `residual_exclusions`. An empty order requests nothing, so it gives no row. Inclusive boundaries, slack
    /// one, or coincident contradictory rows can leave exclusions inside. A box run recounts both fields for every
    /// trimmer, so a custom trimmer can return an empty vector.
    pub residual_exclusion_indices: Vec<usize>,
}

impl TrimResult {
    /// Return whether no requested exclusion remains inside the selected box: `residual_exclusion_indices` is empty.
    pub fn all_requested_exclusions_removed(&self) -> bool {
        self.residual_exclusion_indices.is_empty()
    }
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

/// Sampling, growth, trimming, stopping, and diagnostic retention settings of a box run.
///
/// Only performance rows get a ranking score. A physical row gets only its physical-feasibility
/// label from the signs of its deficits, so the options hold no physical scoring policy and no
/// physical weights.
///
/// Deserialization rejects unknown fields, so a misspelled or unsupported field is an input error
/// instead of a silently dropped value.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxSsoOptions {
    /// Combination of good performance and physical feasibility. Default: [`RequirementSpace::Omega2`].
    pub requirement_space: RequirementSpace,
    /// Ranking policy of the performance rows. Labels still come from the deficit signs. Default:
    /// `DeficitScoringPolicy::default()`.
    pub performance_scoring: DeficitScoringPolicy,
    /// Finite positive ranking weights: one scalar, or one per performance requirement. Default: `None`,
    /// which uses unit weights.
    pub performance_weights: Option<Array1<f64>>,
    /// Positive sample count per iteration of a phase without a schedule. Default: `100`.
    pub number_samples: usize,
    /// Positive sample counts of the exploration iterations. The final entry repeats. Default: empty, which
    /// uses `number_samples`.
    pub exploration_samples: Vec<usize>,
    /// Positive sample counts of the consolidation iterations. The final entry repeats. Default: empty,
    /// which uses `number_samples`.
    pub consolidation_samples: Vec<usize>,
    /// Total iterations to divide when at least one phase limit is absent ([`phase_iterations`]).
    /// Default: `None`, which means 40.
    ///
    /// [`phase_iterations`]: Self::phase_iterations
    pub maximum_iterations: Option<usize>,
    /// Explicit exploration iteration limit. Default: `None`, which takes a share of `maximum_iterations`.
    pub maximum_exploration_iterations: Option<usize>,
    /// Explicit consolidation iteration limit. Default: `None`, which takes a share of `maximum_iterations`.
    pub maximum_consolidation_iterations: Option<usize>,
    /// Cap of evaluated rows over the run. A batch that would exceed it does not run. Default: `None`, no cap.
    pub maximum_function_evaluations: Option<usize>,
    /// Additional cap of evaluated exploration rows, under the rule of `maximum_function_evaluations`.
    /// Default: `None`.
    pub maximum_exploration_evaluations: Option<usize>,
    /// Additional cap of evaluated consolidation rows, under the rule of `maximum_function_evaluations`.
    /// Default: `None`.
    pub maximum_consolidation_evaluations: Option<usize>,
    /// Initial face motion of a growth step, as a fraction of the domain side length. Finite and
    /// nonnegative. Default: `0.1`.
    pub growth_rate: f64,
    /// Adapt the next growth rate from the sampled purity and the measured growth. Default: `true`.
    /// `false` keeps `growth_rate` for every exploration iteration.
    pub adaptive_growth: bool,
    /// Leave the growth rate unchanged after a fully acceptable sample. Default: `true`.
    pub do_not_adapt_on_full_purity: bool,
    /// Smallest adapted growth rate, finite and nonnegative. Default: `0.0`.
    pub minimum_growth_rate: f64,
    /// Largest adapted growth rate, at least `minimum_growth_rate`. Default: `0.2`.
    pub maximum_growth_rate: f64,
    /// Lower clip of the sampled purity that adaptation reads, in `[0, 1]`. Default: `0.001`.
    pub minimum_purity_for_adaptation: f64,
    /// Upper clip of the sampled purity that adaptation reads, in `[minimum_purity_for_adaptation, 1]`, and
    /// below 1 with adaptive growth. Default: `0.999`.
    pub maximum_purity_for_adaptation: f64,
    /// Lower clip of the growth-rate multiplier, finite and nonnegative. Default: `0.2`.
    pub minimum_growth_factor: f64,
    /// Upper clip of the growth-rate multiplier, at least `minimum_growth_factor`. Default: `1.5`.
    pub maximum_growth_factor: f64,
    /// Desired acceptable fraction of a sample, in `[0, 1]`. Adaptive growth needs a positive value.
    /// Default: `0.7`.
    pub target_accepted_fraction: f64,
    /// Purity in `[0, 1]` below which an exploration sample rolls back, with adaptive growth.
    /// Default: `0.15`.
    pub minimum_purity_reset: f64,
    /// Policy that turns the sampled purity into the next growth rate. Default: [`GrowthAdaptation::Volume`].
    pub growth_adaptation: GrowthAdaptation,
    /// Lower endpoint `m` of the effective dimensional exponent of the two volume policies. Default: `1.0`.
    ///
    /// Domain: finite and positive, normally at most the design dimension `n`. The volume policies use the
    /// exponent `e = n - (n - m) * f`, where `f` in `[0, 1]` is the acceptable fraction of the added volume.
    /// So `e` lies between `m` and `n`. Little acceptable added volume uses the dimensional exponent `n`;
    /// mostly acceptable added volume uses an exponent close to `m`. `m = n` gives the fixed exponent `n`.
    /// [`GrowthAdaptation::Linear`] and a custom growth callback ignore it. Saved records without this
    /// field read back with the default.
    #[serde(default = "default_minimum_growth_exponent")]
    pub minimum_growth_exponent: f64,
    /// Largest geometry change, finite and nonnegative, at which exploration can converge, when
    /// `fixed_exploration_iterations` is `false`. The built-in change is relative to the domain.
    /// Default: `0.01`.
    pub exploration_geometry_tolerance: f64,
    /// Sampled purity in `[0, 1]` that exploration convergence needs. Default: `0.95`.
    pub exploration_purity: f64,
    /// Sampled purity in `[0, 1]` that consolidation convergence needs. Default: `1.0`.
    pub consolidation_purity: f64,
    /// Run every exploration iteration without the purity and geometry convergence stop. Default: `true`.
    pub fixed_exploration_iterations: bool,
    /// Run every consolidation iteration without the purity convergence stop. Default: `true`.
    pub fixed_consolidation_iterations: bool,
    /// Compute and keep the geometry change of every accepted exploration batch, also with fixed
    /// exploration iterations and for a batch that cannot converge. Without it, only a batch that can
    /// converge (convergence enabled, a completed trim, and purity at least `exploration_purity`) runs the
    /// comparison. Default: `false`.
    pub save_geometry_change: bool,
    /// Removal order of the excluded rows in trimming. Default:
    /// [`TrimmingOrderMode::ScoreAscendingThenDescending`].
    pub trimming_order: TrimmingOrderMode,
    /// Removal order of leanness, independent of `trimming_order`. Default: `ScoreAscending` (lowest score first).
    ///
    /// Iteration leanness and final leanness visit the rows that are not useful in this order. `ScoreDescending`
    /// visits the highest score first, and `Random` draws a permutation from the run generator, so every later draw
    /// of the run changes. Sorts are stable: equal scores keep their row order. Leanness takes one order, so
    /// `ScoreAscendingThenDescending` is an input error. A `leanness_ordering` callback takes precedence over it.
    /// Saved records without this field read back with the default.
    #[serde(default = "default_leanness_order")]
    pub leanness_order: TrimmingOrderMode,
    /// Controls of the trimming search. Default: `TrimOptions::default()`.
    pub trimming: TrimOptions,
    /// When leanness removes the faces that no useful row supports. Default: [`LeannessPolicy::Always`].
    pub apply_leanness: LeannessPolicy,
    /// Keep one record per iteration. Counts stay available when `false`. Default: `true`.
    pub retain_history: bool,
    /// Keep a copy of the samples in each kept record. Default: `false`.
    pub save_evaluated_samples: bool,
    /// Keep the evaluator output, with its metadata, in each kept record. Default: `false`.
    pub save_evaluation: bool,
    /// Keep the evaluator metadata of each batch in [`BoxIterationRecord::evaluation_metadata`].
    /// Default: `false`. The value is shared with the evaluation, not copied, and not serialized.
    /// `save_evaluation` also keeps it. Saved records without this field read back with `false`.
    #[serde(default)]
    pub save_evaluation_metadata: bool,
    /// Keep the labels and scores in each kept record. Default: `false`.
    pub save_labels: bool,
    /// Keep the candidate box before trimming in each kept record. Default: `false`.
    pub save_candidate_box_before_trim: bool,
    /// Keep the accepted box after trimming in each kept record. Default: `false`.
    pub save_candidate_box_after_trim: bool,
}

impl Default for BoxSsoOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            requirement_space: RequirementSpace::Omega2,
            performance_scoring: DeficitScoringPolicy::default(),
            performance_weights: None,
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
            minimum_growth_exponent: default_minimum_growth_exponent(),
            exploration_geometry_tolerance: 0.01,
            exploration_purity: 0.95,
            consolidation_purity: 1.0,
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            save_geometry_change: false,
            trimming_order: TrimmingOrderMode::ScoreAscendingThenDescending,
            leanness_order: default_leanness_order(),
            trimming: TrimOptions::default(),
            apply_leanness: LeannessPolicy::Always,
            retain_history: true,
            save_evaluated_samples: false,
            save_evaluation: false,
            save_evaluation_metadata: false,
            save_labels: false,
            save_candidate_box_before_trim: false,
            save_candidate_box_after_trim: false,
        }
    }
}

/// Return the default minimum growth exponent `1.0` of the volume growth policies.
/// Serde uses it for saved box option records that do not hold the field.
pub(crate) const fn default_minimum_growth_exponent() -> f64 {
    1.0
}

/// Return the default leanness order `ScoreAscending`. The enum default is the two-order mode, which leanness
/// rejects, so Serde uses this function for saved box option records that do not hold the field.
pub(crate) const fn default_leanness_order() -> TrimmingOrderMode {
    TrimmingOrderMode::ScoreAscending
}

/// Require a leanness order that gives one order: `ScoreAscending`, `ScoreDescending`, or `Random`.
/// Leanness takes one removal order, so `ScoreAscendingThenDescending` is an input error.
pub(crate) fn validate_leanness_order(mode: TrimmingOrderMode) -> Result<()> {
    if mode == TrimmingOrderMode::ScoreAscendingThenDescending {
        Err(DesignOptError::InvalidInput(
            "leanness_order must give one order: score-ascending, score-descending, or random"
                .into(),
        ))
    } else {
        Ok(())
    }
}

/// Require a finite positive minimum growth exponent `m` of the volume growth policies.
/// The effective exponent `n - (n - m) * f` then stays positive for every added-volume fraction `f` in `[0, 1]`.
pub(crate) fn validate_minimum_growth_exponent(value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(DesignOptError::InvalidInput(
            "minimum_growth_exponent must be finite and positive".into(),
        ))
    }
}

impl BoxSsoOptions {
    /// Check the options before a run.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid trimming controls ([`TrimOptions::validate`]), a minimum growth exponent
    /// that is not finite and positive, a leanness order with two orders, weights that are not finite and
    /// positive, a zero sample count, a fraction outside `[0, 1]` or with misordered purity clips, adaptive
    /// growth with `maximum_purity_for_adaptation = 1` or `target_accepted_fraction = 0`, and growth rates,
    /// factors, or the geometry tolerance that are negative, not finite, or misordered.
    pub fn validate(&self) -> Result<()> {
        self.trimming.validate()?;
        validate_minimum_growth_exponent(self.minimum_growth_exponent)?;
        validate_leanness_order(self.leanness_order)?;
        if self
            .performance_weights
            .iter()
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
            self.target_accepted_fraction,
        ];
        if fractions
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            || self.minimum_purity_for_adaptation > self.maximum_purity_for_adaptation
            || (self.adaptive_growth
                && (self.maximum_purity_for_adaptation == 1.0
                    || self.target_accepted_fraction == 0.0))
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

    /// Return the options that a run executes: the effective options.
    ///
    /// Input: the requested options. Output: a validated copy with these rules applied:
    ///
    /// 1. The phase limits come from `phase_iterations`. Two explicit limits stay as given. Otherwise the total
    ///    (`maximum_iterations`, default 40) gives `total / 2` to exploration and the rest to consolidation
    ///    without explicit limits, and `max(0, total - explicit)` to the other phase with one explicit limit.
    /// 2. `maximum_iterations` becomes the sum of the two phase limits.
    /// 3. `exploration_samples` and `consolidation_samples` become the executed phase schedules. An empty
    ///    schedule becomes `vec![number_samples]`.
    /// 4. `number_samples` becomes `c` when both phase schedules equal `vec![c]`. Otherwise it keeps its value.
    /// 5. With `adaptive_growth`, `growth_rate` is clipped to `[minimum_growth_rate, maximum_growth_rate]`.
    ///
    /// Every other field keeps its value. The rules are idempotent: the effective options of effective options
    /// are equal to them. The record states what ran. It is not a template for a new run: its explicit phase
    /// fields take precedence over a later edit of `maximum_iterations` or `number_samples`. Rule 4 restates only
    /// one constant count, because `number_samples` cannot hold a schedule; the phase fields always state the
    /// executed schedules.
    ///
    /// # Errors
    ///
    /// The errors of [`validate`](Self::validate).
    pub fn effective_options(&self) -> Result<BoxSsoOptions> {
        let (exploration, consolidation) = self.phase_iterations()?;
        let mut effective = self.clone();
        effective.maximum_exploration_iterations = Some(exploration);
        effective.maximum_consolidation_iterations = Some(consolidation);
        effective.maximum_iterations = Some(exploration.saturating_add(consolidation));
        for schedule in [
            &mut effective.exploration_samples,
            &mut effective.consolidation_samples,
        ] {
            if schedule.is_empty() {
                *schedule = vec![self.number_samples];
            }
        }
        if let ([first], [second]) = (
            effective.exploration_samples.as_slice(),
            effective.consolidation_samples.as_slice(),
        ) && first == second
        {
            effective.number_samples = *first;
        }
        if self.adaptive_growth {
            effective.growth_rate = self
                .growth_rate
                .clamp(self.minimum_growth_rate, self.maximum_growth_rate);
        }
        Ok(effective)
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

    /// Return the exploration and consolidation iteration limits.
    ///
    /// Two explicit limits stay as given. Otherwise `maximum_iterations` (40 when `None`) gives half,
    /// rounded down, to exploration and the rest to consolidation, or the remainder to the phase without an
    /// explicit limit. Row caps never change the limits.
    ///
    /// # Errors
    ///
    /// The errors of [`validate`](Self::validate).
    pub fn phase_iterations(&self) -> Result<(usize, usize)> {
        self.validate()?;
        let (exploration, consolidation) = (
            self.maximum_exploration_iterations,
            self.maximum_consolidation_iterations,
        );
        if let (Some(a), Some(b)) = (exploration, consolidation) {
            return Ok((a, b));
        }
        let total = self.maximum_iterations.unwrap_or(40);
        Ok(match (exploration, consolidation) {
            (None, None) => (total / 2, total - total / 2),
            (Some(a), None) => (a, total.saturating_sub(a)),
            (None, Some(b)) => (total.saturating_sub(b), b),
            _ => unreachable!(),
        })
    }
}

/// Nonnegative elapsed seconds for the three stages of a component trimming search.
///
/// Each field sums its stage across all passes. Their sum is at most the containing
/// iteration's `trim` time. It excludes initial evidence refresh and complete-pass comparison.
/// Iteration leanness is separate. An absent optional summary means unavailable timing;
/// a zero field means the measured stage performed no work.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TrimmingTimings {
    /// Seconds spent proposing cuts.
    pub propose: f64,
    /// Seconds spent finding trial membership and ranking proposals, including trial copies and diagnostics.
    pub rank: f64,
    /// Seconds spent applying selected cuts in full and finding their membership.
    pub apply: f64,
}

/// Nonnegative elapsed seconds for the defining stages of one box or component iteration.
///
/// Box and component records share this type. Each field times one stage. A stage field is `None` when the
/// stage did not run in this iteration. A recorded `Some(0.0)` is a measured duration. `total` is always
/// measured. The stages do not overlap, so the sum of the `Some` stages is at most `total`. Other iteration
/// work, such as building the record copies, is not timed separately.
///
/// Availability:
///
/// - `adapt_growth_rate` and `grow` run for every exploration batch, also a rolled-back one, and never in consolidation.
/// - `generate`, `evaluate`, `label`, and `count` run for every batch.
/// - `shape` and `prepare` never run in a box run. A component batch runs `prepare` when it trims, and `shape` when it
///   trims with a shape policy for its phase, also when the shape sampler returns no row.
/// - `trimming_order` and `trim` run when the batch trims: an accepted exploration batch, also one whose rows are all
///   acceptable, and a valid consolidation batch below `consolidation_purity`.
/// - `leanness` runs with `LeannessPolicy::Always` for every batch that is not rolled back or invalid. A component
///   trim without an available trimmed measure gives leanness no region, so it stays `None` there.
/// - `measure` runs for every box batch and every component consolidation batch, also an invalid one. A component
///   exploration batch measures its grown regions inside `grow`, so a rolled-back one has no `measure`.
/// - `convergence` runs for every batch that is not rolled back or invalid.
///
/// A measure that runs inside the trimming search stays in `trim`: a box trimmer measures its candidate boxes, and
/// component trimming measures its selected regions when a record keeps the trim or the cut ranking needs measures.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct IterationTimings {
    /// Rollback decision and growth-rate update seconds of an exploration batch. `None` in consolidation.
    pub adapt_growth_rate: Option<f64>,
    /// Growth seconds of the accepted region. Component runs include the measurement of the grown regions.
    /// `None` in consolidation.
    pub grow: Option<f64>,
    /// Sampling seconds, including padding rows and the sampler output checks.
    pub generate: Option<f64>,
    /// Evaluator seconds, including the check of its output rows.
    pub evaluate: Option<f64>,
    /// Seconds that turn deficits into labels and scores.
    pub label: Option<f64>,
    /// Seconds that count the label populations and the sampled purity.
    pub count: Option<f64>,
    /// Seconds that build the boundary-shape rows of a component trim. `None` when the shape sampler did not run.
    pub shape: Option<f64>,
    /// Seconds that assemble the reused, padding, and shape rows of a component trim. `None` without a component trim.
    pub prepare: Option<f64>,
    /// Removal-order seconds of the trimming search, excluding the leanness order. `None` without a trim.
    pub trimming_order: Option<f64>,
    /// Trimming seconds, including the input, order, and result checks. `None` without a trim.
    /// Order generation, iteration leanness, and measures outside the search are separate stages.
    pub trim: Option<f64>,
    /// Iteration leanness seconds, including its own order but excluding the measure of the lean geometry.
    /// `None` when iteration leanness did not run.
    pub leanness: Option<f64>,
    /// Region measurement seconds outside growth and outside the trimming search: the pre-trim measure, and the
    /// measures of trimmed and lean geometry, with the lean-box membership and useful fraction.
    pub measure: Option<f64>,
    /// Convergence test seconds: the geometry comparison and purity test of exploration, or the purity test of
    /// consolidation. `None` for a rolled-back or invalid batch.
    pub convergence: Option<f64>,
    /// Whole-iteration seconds before the progress callback and record retention. Always measured.
    pub total: f64,
}

/// Wall-clock seconds of the final processing of one solution space optimization (SSO) run.
///
/// Final processing starts after the last iteration of the phase loops. It applies the final leanness when the
/// policy asks for it, checks the retained useful evidence (the witness check), classifies the stop, and measures
/// the returned geometry. Iteration records do not contain this work.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FinalizationTimings {
    /// Seconds of the final leanness, including its removal order; component runs also include the measure of the
    /// lean regions. `None` means that final leanness did not run: the policy is `Never`, or the run has no accepted
    /// evaluated evidence. A recorded `0.0` is a measured duration.
    pub leanness: Option<f64>,
    /// Seconds from the end of the phase loops until the result is built: the final leanness, the witness check, the
    /// stop classification, and the final measures (box runs also measure the domain). It includes `leanness`.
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
    /// Sampled count of designs that meet all performance requirements.
    pub number_good: usize,
    /// Sampled count of designs that meet all physical feasibility requirements.
    pub number_physically_feasible: usize,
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
    /// Next-rate decision, or None during consolidation.
    pub growth_rate_update: Option<GrowthRateUpdate>,
    /// Reduced next rate after rollback, otherwise None.
    pub growth_rate_after_rollback: Option<f64>,
    /// Requested exploration geometry comparison, otherwise None.
    pub geometry_change: Option<f64>,
    /// Whether prior geometry was retained after an unsuitable sample.
    pub rolled_back: bool,
    /// Pre-trim weighted geometric measure.
    pub measure_before: f64,
    /// Weighted geometric measure of the accepted box: the lean box when iteration leanness ran, else the
    /// trimmed box. The prior measure on rollback.
    pub measure_after: f64,
    /// Stage elapsed times.
    pub timings: IterationTimings,
    /// Candidate-box side lengths before trimming, one per design variable.
    pub interval_size_before_trim: Array1<f64>,
    /// Side lengths of the accepted box, one per design variable: the lean box when iteration leanness ran, else
    /// the trimmed box. Rollback keeps the prior box.
    pub interval_size_after_trim: Array1<f64>,
    /// Copy of the candidate box before trimming, with `save_candidate_box_before_trim`.
    pub candidate_box_before_trim: Option<DesignBox>,
    /// Copy of the accepted box, with `save_candidate_box_after_trim`: the lean box when iteration leanness
    /// ran, else the trimmed box.
    pub candidate_box_after_trim: Option<DesignBox>,
    /// Copy of the evaluated design rows, with `save_evaluated_samples`.
    pub samples: Option<Array2<f64>>,
    /// Copy of the evaluator output, with `save_evaluation`.
    pub evaluation: Option<DesignEvaluation>,
    /// Evaluator metadata of this batch when `save_evaluation_metadata` or `save_evaluation` is true; otherwise
    /// `None`, also when the evaluator attached none. The value is shared with the evaluation and not serialized.
    #[serde(skip)]
    pub evaluation_metadata: Option<EvaluationMetadata>,
    /// Copy of the row labels and scores, with `save_labels`.
    pub labels: Option<DesignLabels>,
    /// Actual trimming evidence; absent for rollback or a purity-satisfied consolidation step.
    ///
    /// It describes the result of the trimming function: its box, its measure, its pass count and completion, and
    /// the requested exclusions that remain inside its box (`residual_exclusions`, recounted by the workflow).
    /// Iteration leanness (`apply_leanness = Always`) then changes the accepted box, but not this evidence. The
    /// after-trim fields (`measure_after`, `interval_size_after_trim`, `candidate_box_after_trim`) describe the
    /// accepted box. So a residual exclusion that leanness removes still counts here: the count measures the trim,
    /// not the leanness.
    pub trimming: Option<TrimResult>,
}

/// Generator algorithm and seed of a run started with [`optimize_box_seeded`](crate::optimize_box_seeded).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomProvenance {
    /// Name of the generator algorithm.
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
    /// Requested options, copied before the run. They can configure a new run, where an edit of a generic field,
    /// such as `maximum_iterations`, takes effect.
    pub options: BoxSsoOptions,
    /// Effective options: the settings that the run executed, from `options.effective_options()`. They state the
    /// allocated phase limits, the executed sample schedules, and the clipped initial growth rate. They are a record,
    /// not a template: their explicit phase fields take precedence over a later edit of `maximum_iterations`.
    pub effective_options: BoxSsoOptions,
    /// Value of `DesignEvaluator::snapshot`, taken once after the input checks and before the first batch, also when
    /// no batch runs. `None` when the evaluator supplies no snapshot, as closures do. The value is not serialized.
    #[serde(skip)]
    pub evaluator_snapshot: Option<EvaluationMetadata>,
    /// One record per completed iteration, with `retain_history`; empty otherwise.
    pub iterations: Vec<BoxIterationRecord>,
    /// Actual completed sample batches, independent of retention.
    pub n_iterations: usize,
    /// Completed evaluator rows, independent of retention.
    pub evaluated_rows: usize,
    /// Actual evaluator calls.
    pub evaluation_batches: usize,
    /// Logical reason for termination.
    pub termination_reason: SsoTerminationReason,
    /// Every applicable stopping fact, in priority order.
    pub termination_reasons: Vec<SsoTerminationReason>,
    /// Work counts and independent run facts: evaluated rows and batches per phase, exhausted caps and limits,
    /// purity, convergence, the last batch, and incomplete trimming searches. Filled also without history.
    pub operation_summary: SsoOperationSummary,
    /// At least one accepted useful evaluated row remains inside final geometry.
    pub has_useful_retained_evidence: bool,
    /// Final geometric measure with useful fraction one.
    pub final_measure: f64,
    /// Configured measure of the domain with useful fraction one. None when it is not finite.
    /// Iteration summaries divide by this value, so the units of one measure function cancel.
    pub domain_measure: Option<f64>,
    /// Full elapsed wall time in seconds, from after the input checks until the result is built.
    pub elapsed_seconds: f64,
    /// Seconds of the final processing after the phase loops, and of the final leanness within it.
    pub finalization_timings: FinalizationTimings,
    /// Seed and algorithm when the seeded entry point owns the generator; otherwise None.
    pub random_provenance: Option<RandomProvenance>,
    /// Copy of the run generator after option and input validation and before the first draw.
    /// `None` when the generator is not a `ChaCha8Rng`: the run cannot copy the state of an unknown generator type.
    /// The copy holds values (key, stream, and word position), not a reference, so later draws do not change it.
    /// It also works for a generator that the caller advanced before the run. Replay: passing
    /// `result.initial_rng_state.clone()` as the generator, with the same inputs, options, callbacks, and a
    /// deterministic evaluator, repeats the run. The seeded entry point records `ChaCha8Rng::seed_from_u64(seed)`.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

/// Copy the state of a run generator when it is a `ChaCha8Rng`, or return `None` for another generator type.
///
/// The copy is independent of later draws. Type erasure (`std::any::Any`) finds the concrete generator type
/// at run time, so the generator type must own its state (`'static`).
pub(crate) fn initial_generator_state<R: rand::Rng + 'static>(rng: &R) -> Option<ChaCha8Rng> {
    (rng as &dyn std::any::Any)
        .downcast_ref::<ChaCha8Rng>()
        .cloned()
}

/// Custom box measure: a finite nonnegative value from a box and its useful fraction in `[0, 1]`.
///
/// `None` marks an unavailable fraction: a lean box without sample rows gives no information about
/// usefulness, and a zero would state an empty box. The built-in measure then uses the unweighted volume.
pub type BoxMeasure<'a> = dyn Fn(&DesignBox, Option<f64>) -> Result<f64> + 'a;

/// Callback after each completed iteration. Returning `true` stops the run with
/// [`SsoTerminationReason::Stopped`].
pub type BoxProgress<'a> = dyn FnMut(&BoxIterationRecord) -> bool + 'a;

/// Caller sampler of a box run. The run checks the row count, the width, finiteness, and containment.
pub trait BoxSampler {
    /// Return exactly `count` finite rows inside `bounds`, one column per box coordinate.
    /// Draw from `rng`, the run generator, so that a seeded run repeats.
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
    /// Call the closure.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Array2<f64>> {
        self(bounds, count, rng)
    }
}

/// Caller trimming search that replaces [`trim_box_with_measure`](crate::trim_box_with_measure) in a box run.
///
/// The run checks the returned [`TrimResult`]: a box inside `candidate`, at most `options.maximum_passes`
/// passes, and a finite nonnegative measure. Otherwise the run fails with `InvalidInput` or `Numerical`.
/// The run recounts the residual exclusions itself.
pub trait BoxTrimmer {
    /// Select a box inside `candidate` that excludes the rows of `orders` and keeps the `viable` rows when
    /// possible. The arguments are those of [`trim_box_with_measure`](crate::trim_box_with_measure).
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
/// The workflow calls this policy only after positive measured growth, with a finite added-volume fraction.
pub type BoxGrowthAdaptation<'a> = dyn FnMut(f64, f64, usize, f64) -> Result<f64> + 'a;

/// Optional mutable score callbacks for each deficit group. Missing callbacks use built-in policies.
/// Ranking never changes satisfaction labels, which depend only on the original deficits.
///
/// Compensation scoring and `ScoreThresholdDecision::select_with_scorers` rank both deficit groups,
/// so they take this full set. Box and component runs rank only performance rows, so they take
/// [`PerformanceScorers`].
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

/// Optional mutable score callbacks for the performance rows of a box or component run.
/// Missing callbacks use the built-in performance policy of the run options.
///
/// Input of each callback: the prepared performance deficit rows and the expanded positive weights.
/// Output: one finite score per row, of either sign. Explicit rejection rows bypass the callbacks.
/// The scores rank rows for trimming only. Satisfaction labels depend only on the original deficits.
///
/// A run labels a physical row only by the signs of its deficits and keeps no physical score.
/// A physical scorer would therefore change no output, so this type has none. Compensation
/// scoring ranks physical rows and takes [`LabelScorers`].
#[derive(Default)]
pub struct PerformanceScorers<'a> {
    /// Rank satisfying performance rows. Inactive requirements arrive as NaN.
    pub performance_good: Option<&'a mut dyn DeficitScore>,
    /// Rank finite violating performance rows. Rejection bypasses this callback.
    pub performance_bad: Option<&'a mut dyn DeficitScore>,
}

/// Caller removal orders of a box run.
///
/// Each returned vector is one removal order: a permutation of the selected rows, as zero-based indices
/// into the selection. The run checks each permutation. An empty result requests no trimming pass.
pub trait BoxOrdering {
    /// Return the removal orders for the scores of the selected rows. Each score is finite or `+inf`.
    fn order(&mut self, scores: ArrayView1<'_, f64>) -> Result<Vec<Vec<usize>>>;
}

impl<F> BoxOrdering for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Vec<Vec<usize>>>,
{
    /// Call the closure.
    fn order(&mut self, scores: ArrayView1<'_, f64>) -> Result<Vec<Vec<usize>>> {
        self(scores)
    }
}

/// Optional callbacks of a box run ([`optimize_box_with`](crate::optimize_box_with)). An absent callback
/// selects the built-in behavior.
#[derive(Default)]
pub struct BoxSsoCallbacks<'a> {
    /// Replace the exploration geometry comparison with a finite nonnegative scalar.
    pub geometry_change: Option<&'a mut BoxGeometryChange<'a>>,
    /// Custom measure ([`BoxMeasure`]) that replaces the volume weighted by the useful fraction. The run
    /// rejects a nonfinite or negative value.
    pub measure: Option<&'a BoxMeasure<'a>>,
    /// Observe every completed iteration even when history retention is disabled.
    pub progress: Option<&'a mut BoxProgress<'a>>,
    /// Caller sampler ([`BoxSampler`]) that replaces the uniform draws in the box.
    pub sampler: Option<&'a mut dyn BoxSampler>,
    /// Caller trimming search ([`BoxTrimmer`]).
    pub trimmer: Option<&'a mut dyn BoxTrimmer>,
    /// Custom growth multiplier ([`BoxGrowthAdaptation`]). The rate and factor bounds of the options still
    /// apply.
    pub growth_adaptation: Option<&'a mut BoxGrowthAdaptation<'a>>,
    /// Callbacks that rank the good and the bad performance rows.
    pub scorers: PerformanceScorers<'a>,
    /// Caller removal orders of trimming ([`BoxOrdering`]). They replace `options.trimming_order`.
    pub ordering: Option<&'a mut dyn BoxOrdering>,
    /// Caller removal order of leanness, independent of `ordering`. It must return one order. It replaces
    /// `options.leanness_order`.
    pub leanness_ordering: Option<&'a mut dyn BoxOrdering>,
}

/// Mutable comparison of two same-domain boxes, returning a finite nonnegative geometry change.
pub type BoxGeometryChange<'a> = dyn FnMut(&DesignBox, &DesignBox) -> Result<f64> + 'a;
