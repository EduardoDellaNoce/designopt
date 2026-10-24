//! Group witnessed subsets and retain explicit unresolved coverage and operation counts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::common::{classify_common_rows, unavailable_common};
use super::*;

/// Conclusive common-design evidence for one explicitly identified subset.
#[derive(Debug, Clone, Serialize)]
pub struct SubsetResult {
    /// Sorted original variant indices.
    pub members: Vec<usize>,
    /// Verified witness or certified infeasibility. Search misses are not stored.
    pub result: CommonDesignResult,
}

/// Clique selection strategy. None of these methods certifies a globally minimum cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CliqueSelectionMethod {
    /// Select repeat search through eight variants, depth level through thirty, then backtracking.
    Auto,
    /// Try eligible subsets by decreasing cardinality.
    RepeatSearch,
    /// Retry recorded alternatives at each depth before removing that depth.
    DepthLevel,
    /// Remove the last member of one greedy clique after an unresolved joint search.
    PureBacktracking,
}

/// Operation-wide grouping controls, separate from score-solver controls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupingOptions {
    /// Maximum actual common-design finder calls. Memo hits and proof prunes consume no calls.
    pub evaluation_budget: Option<usize>,
    /// Native optional classification-cell cap.
    pub maximum_classification_cells: Option<usize>,
    /// Keep accepted group search records in addition to conclusive subset summaries.
    pub retain_history: bool,
    /// Largest automatic repeat-search problem size.
    pub auto_repeat_search_maximum_variants: usize,
    /// Largest automatic depth-level problem size.
    pub auto_depth_level_maximum_variants: usize,
}

impl Default for GroupingOptions {
    /// Use no operation budget and select the documented 8/30 automatic method thresholds.
    fn default() -> Self {
        Self {
            evaluation_budget: None,
            maximum_classification_cells: None,
            retain_history: false,
            auto_repeat_search_maximum_variants: 8,
            auto_depth_level_maximum_variants: 30,
        }
    }
}

impl GroupingOptions {
    /// Validate positive ordered automatic method thresholds.
    pub fn validate(&self) -> Result<()> {
        if self.auto_repeat_search_maximum_variants == 0
            || self.auto_repeat_search_maximum_variants > self.auto_depth_level_maximum_variants
        {
            return Err(DesignOptError::InvalidInput(
                "clique automatic thresholds must be positive and ordered".into(),
            ));
        }
        Ok(())
    }
}

/// Caller-supplied common-design finder. Feasible answers are verified independently.
pub type CommonDesignFinder<'a> =
    dyn FnMut(&[&dyn CandidateRegion]) -> Result<CommonDesignResult> + 'a;

/// Optional callbacks for one grouping operation. Memo answers never escape as mutable state.
#[derive(Default)]
pub struct GroupingExecution<'a> {
    /// Standard score, physical, guidance, and solver callbacks.
    pub common: CommonDesignExecution<'a>,
    /// Optional complete finder replacing the standard common-design search.
    pub finder: Option<&'a mut CommonDesignFinder<'a>>,
}

/// Witnessed cover of the explicitly listed variant indices.
#[derive(Debug, Clone, Serialize)]
pub struct GroupingResult {
    /// Canonical group labels aligned with variant_indices.
    pub assignment: AssignmentScheme,
    /// Original index of each assigned variant.
    pub variant_indices: Vec<usize>,
    /// Original indices without a verified group witness.
    pub unresolved_variants: Vec<usize>,
    /// One finite verified witness per canonical group.
    pub designs: Vec<Array1<f64>>,
    /// One admissible outer box per group.
    pub bounds: Vec<Option<DesignBox>>,
    /// Whether all random proposal boxes contain each region's accepted set; unavailable for clique search.
    pub proposal_support_complete: Option<bool>,
    /// Detailed native stopping evidence.
    pub termination: FamilyTermination,
    /// Shared external completion vocabulary.
    pub stop_reason: FamilyStopReason,
    /// Actual work and discrete decisions, independent of history retention.
    pub diagnostics: FamilyDiagnostics,
    /// Optional accepted-group records.
    pub history: Option<Vec<CommonDesignResult>>,
    /// Conclusive subset answers in insertion order.
    pub subset_results: Vec<SubsetResult>,
}

impl GroupingResult {
    /// Return true exactly when every input variant has a verified witness.
    pub fn complete(&self) -> bool {
        self.unresolved_variants.is_empty()
    }
}

/// Call-local conclusive subset answers and minimal failed patterns.
#[derive(Default)]
pub(super) struct SearchMemo {
    answers: BTreeMap<Vec<usize>, CommonDesignResult>,
    order: Vec<Vec<usize>>,
    failed: Vec<Vec<usize>>,
}

impl SearchMemo {
    /// Return a direct conclusive answer, without treating search misses as proofs.
    pub(super) fn get(&self, members: &[usize]) -> Option<CommonDesignResult> {
        self.answers.get(members).cloned()
    }

    /// Return whether a stored infeasible subset proves this group infeasible.
    pub(super) fn failed_superset(&self, members: &[usize]) -> bool {
        self.failed
            .iter()
            .any(|failed| failed.iter().all(|member| members.contains(member)))
    }

    /// Store conclusive evidence and keep only inclusion-minimal failed patterns.
    pub(super) fn store(&mut self, members: &[usize], result: &CommonDesignResult) {
        if result.outcome == SearchOutcome::SearchMiss {
            return;
        }
        if !self.answers.contains_key(members) {
            self.order.push(members.to_vec());
        }
        self.answers.insert(members.to_vec(), result.clone());
        if result.outcome == SearchOutcome::CertifiedInfeasible && !self.failed_superset(members) {
            self.failed
                .retain(|failed| !members.iter().all(|member| failed.contains(member)));
            self.failed.push(members.to_vec());
        }
    }

    /// Copy conclusive subset evidence in the operation's insertion order.
    pub(super) fn results(&self) -> Vec<SubsetResult> {
        self.order
            .iter()
            .map(|members| SubsetResult {
                members: members.clone(),
                result: self.answers[members].clone(),
            })
            .collect()
    }
}

/// One subset search, including actual-call admission and independent finder verification.
pub(super) struct SubsetSearch<'a, 'b, 'c, 'd, R> {
    pub regions: &'a [&'a dyn CandidateRegion],
    pub common: &'b CommonDesignOptions,
    pub options: &'b GroupingOptions,
    pub execution: &'c mut GroupingExecution<'d>,
    pub rng: &'c mut R,
    pub memo: SearchMemo,
    pub diagnostics: FamilyDiagnostics,
    pub termination: FamilyTermination,
}

impl<R: Rng> SubsetSearch<'_, '_, '_, '_, R> {
    /// Query one sorted nonempty subset. None means an ordinary budget/cancellation stop.
    pub(super) fn evaluate(
        &mut self,
        members: &[usize],
        cancellation: &mut Option<&mut dyn FnMut() -> bool>,
    ) -> Result<Option<CommonDesignResult>> {
        if self.termination != FamilyTermination::Complete {
            return Ok(None);
        }
        if cancellation.as_mut().is_some_and(|callback| callback()) {
            self.termination = FamilyTermination::Cancelled;
            return Ok(None);
        }
        add_count(&mut self.diagnostics.pattern_checks, 1)?;
        if let Some(result) = self.memo.get(members) {
            add_count(&mut self.diagnostics.cache_hits, 1)?;
            return Ok(Some(result));
        }
        if self.memo.failed_superset(members) {
            add_count(&mut self.diagnostics.failed_superset_prunes, 1)?;
            let result = unavailable_common(
                SearchOutcome::CertifiedInfeasible,
                None,
                "contains-certified-infeasible-subset",
            );
            self.memo.store(members, &result);
            return Ok(Some(result));
        }
        if self
            .options
            .evaluation_budget
            .is_some_and(|limit| self.diagnostics.common_design_searches >= limit)
        {
            self.termination = FamilyTermination::CommonDesignLimit;
            return Ok(None);
        }
        let selected = members.iter().map(|&i| self.regions[i]).collect::<Vec<_>>();
        let mut common = self.common.clone();
        if let Some(limit) = self.options.maximum_classification_cells {
            let remaining = limit.saturating_sub(self.diagnostics.classification_cells);
            if remaining < members.len() {
                self.termination = FamilyTermination::ClassificationLimit;
                return Ok(None);
            }
            common.maximum_classification_cells = Some(
                common
                    .maximum_classification_cells
                    .map_or(remaining, |cap| cap.min(remaining)),
            );
        }
        let mut result = if let Some(finder) = self.execution.finder.as_mut() {
            finder(&selected)?
        } else {
            find_common_design_with_execution(
                &selected,
                &common,
                self.rng,
                &mut self.execution.common,
                cancellation
                    .as_mut()
                    .map(|callback| &mut **callback as &mut dyn FnMut() -> bool),
            )?
        };
        let mut counts = result.diagnostics.clone();
        counts.common_design_searches = 0;
        merge_diagnostics(&mut self.diagnostics, &counts)?;
        add_count(&mut self.diagnostics.common_design_searches, 1)?;
        if result.outcome == SearchOutcome::Feasible {
            if self
                .options
                .maximum_classification_cells
                .is_some_and(|limit| {
                    selected.len() > limit.saturating_sub(self.diagnostics.classification_cells)
                })
            {
                self.termination = FamilyTermination::ClassificationLimit;
                return Ok(None);
            }
            let bounds = common_bounds(&selected)?.ok_or_else(|| {
                DesignOptError::Evaluation(
                    "common_design finder returned a witness for disjoint bounds".into(),
                )
            })?;
            let design = result.design.as_ref().ok_or_else(|| {
                DesignOptError::Evaluation("feasible finder result has no witness".into())
            })?;
            if design.len() != bounds.dimension()
                || design.iter().enumerate().any(|(i, &value)| {
                    !value.is_finite() || value < bounds.lower()[i] || value > bounds.upper()[i]
                })
            {
                return Err(DesignOptError::Evaluation(
                    "common_design finder returned an invalid feasible witness".into(),
                ));
            }
            let (inside, scores) = classify_common_rows(
                design.view().insert_axis(ndarray::Axis(0)),
                &selected,
                common.use_variant_score,
            )?;
            add_count(&mut self.diagnostics.classification_cells, selected.len())?;
            if !inside[0] {
                return Err(DesignOptError::Evaluation(
                    "common_design finder witness violates membership".into(),
                ));
            }
            if let Some(physical) = self.execution.common.constraint.as_mut() {
                let residual = physical(design.view())?;
                add_count(&mut self.diagnostics.constraint_evaluations, 1)?;
                if residual.iter().any(|value| value.is_nan()) {
                    return Err(DesignOptError::Evaluation(
                        "constraint_function must not contain NaN".into(),
                    ));
                }
                if residual
                    .iter()
                    .any(|&value| value > common.feasibility_tolerance)
                {
                    return Err(DesignOptError::Evaluation(
                        "common_design finder witness violates physical constraints".into(),
                    ));
                }
            }
            let score = if let Some(callback) = self.execution.common.score.as_mut() {
                let values = callback(design.view().insert_axis(ndarray::Axis(0)))?;
                if values.len() != 1 || values[0].is_nan() {
                    return Err(DesignOptError::Evaluation(
                        "score_function must return one non-NaN score per design".into(),
                    ));
                }
                values[0]
            } else {
                scores[0]
            };
            if score > 0.0 {
                return Err(DesignOptError::Evaluation(
                    "common_design finder returned an invalid feasible score".into(),
                ));
            }
            result.score = Some(score);
            result.bounds = Some(bounds);
        }
        self.memo.store(members, &result);
        self.diagnostics.cache_entries = self.memo.answers.len();
        if result.termination == FamilyTermination::Cancelled
            || (result.termination == FamilyTermination::ClassificationLimit
                && self.options.maximum_classification_cells.is_some())
        {
            self.termination = result.termination;
        }
        Ok(Some(result))
    }
}

/// Assemble canonical labels and reorder their witnesses together.
fn assemble_grouping(
    labels: &[Option<usize>],
    accepted: Vec<CommonDesignResult>,
    termination: FamilyTermination,
    diagnostics: FamilyDiagnostics,
    retain_history: bool,
    subset_results: Vec<SubsetResult>,
) -> Result<GroupingResult> {
    let variant_indices = labels
        .iter()
        .enumerate()
        .filter_map(|(i, label)| label.map(|_| i))
        .collect::<Vec<_>>();
    let raw = variant_indices
        .iter()
        .map(|&i| labels[i].expect("covered label exists"))
        .collect::<Vec<_>>();
    let mut order = Vec::new();
    for &label in &raw {
        if !order.contains(&label) {
            order.push(label);
        }
    }
    let mut designs = Vec::new();
    let mut bounds = Vec::new();
    let mut history = retain_history.then(Vec::new);
    for group in order {
        let result = &accepted[group];
        designs.push(
            result
                .design
                .clone()
                .ok_or_else(|| DesignOptError::Numerical("accepted group has no witness".into()))?,
        );
        bounds.push(result.bounds.clone());
        if let Some(records) = history.as_mut() {
            records.push(result.clone());
        }
    }
    Ok(GroupingResult {
        assignment: AssignmentScheme::canonicalize(&raw),
        variant_indices,
        unresolved_variants: labels
            .iter()
            .enumerate()
            .filter_map(|(i, label)| label.is_none().then_some(i))
            .collect(),
        designs,
        bounds,
        proposal_support_complete: None,
        stop_reason: stop_reason(termination),
        termination,
        diagnostics,
        history,
        subset_results,
    })
}

/// Order eligible vertices by witnessed prefix links, remaining witnessed degree, eligible degree, and index.
fn ordered_candidates(
    clique: &[usize],
    remaining: &[usize],
    compatibility: &[Vec<u8>],
) -> Vec<usize> {
    let mut candidates = remaining
        .iter()
        .copied()
        .filter(|i| {
            !clique.contains(i) && clique.iter().all(|&member| compatibility[*i][member] > 0)
        })
        .collect::<Vec<_>>();
    candidates.sort_by_key(|&i| {
        (
            std::cmp::Reverse(
                clique
                    .iter()
                    .filter(|&&member| compatibility[i][member] == 2)
                    .count(),
            ),
            std::cmp::Reverse(
                remaining
                    .iter()
                    .filter(|&&member| compatibility[i][member] == 2)
                    .count(),
            ),
            std::cmp::Reverse(
                remaining
                    .iter()
                    .filter(|&&member| compatibility[i][member] > 0)
                    .count(),
            ),
            i,
        )
    });
    candidates
}

/// Keep the candidate alternatives that admitted each greedy clique depth.
fn greedy_clique(remaining: &[usize], compatibility: &[Vec<u8>]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut clique = vec![ordered_candidates(&[], remaining, compatibility)[0]];
    let mut alternatives = Vec::new();
    loop {
        let ordered = ordered_candidates(&clique, remaining, compatibility);
        if ordered.is_empty() {
            break;
        }
        clique.push(ordered[0]);
        alternatives.push(ordered);
    }
    (clique, alternatives)
}

/// Query eligible subsets by the selected explicit clique policy.
fn select_clique<R: Rng>(
    search: &mut SubsetSearch<'_, '_, '_, '_, R>,
    remaining: &[usize],
    compatibility: &[Vec<u8>],
    method: CliqueSelectionMethod,
    cancellation: &mut Option<&mut dyn FnMut() -> bool>,
) -> Result<Option<(Vec<usize>, CommonDesignResult)>> {
    if method == CliqueSelectionMethod::RepeatSearch {
        let mut singleton_checked = false;
        for size in (1..=remaining.len()).rev() {
            for local in Combinations::new(remaining.len(), size) {
                let members = local.iter().map(|&i| remaining[i]).collect::<Vec<_>>();
                if members.iter().enumerate().any(|(i, &first)| {
                    members[i + 1..]
                        .iter()
                        .any(|&second| compatibility[first][second] == 0)
                }) {
                    continue;
                }
                let Some(result) = search.evaluate(&members, cancellation)? else {
                    return Ok(None);
                };
                if size == 1 && remaining.len() > 1 && !singleton_checked {
                    add_count(&mut search.diagnostics.singleton_fallbacks, 1)?;
                    singleton_checked = true;
                }
                if result.outcome == SearchOutcome::Feasible {
                    return Ok(Some((members, result)));
                }
                add_count(&mut search.diagnostics.backtracking_steps, 1)?;
            }
        }
    } else {
        let (mut clique, mut alternatives) = greedy_clique(remaining, compatibility);
        while !clique.is_empty() {
            let mut members = clique.clone();
            members.sort_unstable();
            let Some(result) = search.evaluate(&members, cancellation)? else {
                return Ok(None);
            };
            if clique.len() == 1 && remaining.len() > 1 {
                add_count(&mut search.diagnostics.singleton_fallbacks, 1)?;
            }
            if result.outcome == SearchOutcome::Feasible {
                return Ok(Some((members, result)));
            }
            if clique.len() == 1 {
                break;
            }
            add_count(&mut search.diagnostics.backtracking_steps, 1)?;
            if method == CliqueSelectionMethod::PureBacktracking {
                clique.pop();
            } else {
                let last = alternatives
                    .last_mut()
                    .expect("non-singleton depth has alternatives");
                last.remove(0);
                if let Some(&replacement) = last.first() {
                    *clique.last_mut().expect("clique has a last member") = replacement;
                } else {
                    alternatives.pop();
                    clique.pop();
                }
            }
        }
    }
    Err(DesignOptError::Evaluation(
        "common_design search could not establish a feasible singleton".into(),
    ))
}

/// Build a witnessed clique cover, preserving unresolved edges and honest partial coverage.
/// Budget counts actual finder calls. Pairwise feasibility alone never certifies a full group.
pub fn clique_compatible_groups<R: Rng>(
    regions: &[&dyn CandidateRegion],
    requested: CliqueSelectionMethod,
    common: &CommonDesignOptions,
    options: &GroupingOptions,
    rng: &mut R,
    execution: &mut GroupingExecution<'_>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<GroupingResult> {
    common.validate()?;
    options.validate()?;
    if !regions.is_empty() {
        validate_regions(regions)?;
    }
    let started = Instant::now();
    let method = if requested != CliqueSelectionMethod::Auto {
        requested
    } else if regions.len() <= options.auto_repeat_search_maximum_variants {
        CliqueSelectionMethod::RepeatSearch
    } else if regions.len() <= options.auto_depth_level_maximum_variants {
        CliqueSelectionMethod::DepthLevel
    } else {
        CliqueSelectionMethod::PureBacktracking
    };
    let mut search = SubsetSearch {
        regions,
        common,
        options,
        execution,
        rng,
        memo: SearchMemo::default(),
        diagnostics: FamilyDiagnostics::default(),
        termination: FamilyTermination::Complete,
    };
    let mut compatibility = vec![vec![0; regions.len()]; regions.len()];
    let mut labels = vec![None; regions.len()];
    let mut accepted = Vec::new();
    'cover: {
        // Preserve ascending triangular pair order before constructing the cover.
        for (first, _) in regions.iter().enumerate() {
            for (second, _) in regions.iter().enumerate().skip(first + 1) {
                let Some(result) = search.evaluate(&[first, second], &mut cancellation)? else {
                    break 'cover;
                };
                let edge = match result.outcome {
                    SearchOutcome::Feasible => 2,
                    SearchOutcome::SearchMiss => 1,
                    SearchOutcome::CertifiedInfeasible => 0,
                };
                compatibility[first][second] = edge;
                compatibility[second][first] = edge;
            }
        }
        let mut remaining = (0..regions.len()).collect::<Vec<_>>();
        while !remaining.is_empty() {
            let Some((members, result)) = select_clique(
                &mut search,
                &remaining,
                &compatibility,
                method,
                &mut cancellation,
            )?
            else {
                break;
            };
            for &member in &members {
                labels[member] = Some(accepted.len());
            }
            accepted.push(result);
            remaining.retain(|member| !members.contains(member));
        }
    }
    search.diagnostics.requested_method = Some(clique_method_name(requested).into());
    search.diagnostics.selected_method = Some(if regions.is_empty() {
        "none".into()
    } else {
        clique_method_name(method).into()
    });
    search.diagnostics.number_product_variants = Some(regions.len());
    search.diagnostics.number_component_variants = Some(accepted.len());
    search.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    assemble_grouping(
        &labels,
        accepted,
        search.termination,
        search.diagnostics,
        options.retain_history,
        search.memo.results(),
    )
}

/// Random coverage controls. Defaults retain the target's 10000 rows and five attempts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomGroupingOptions {
    /// Positive row count per complete sampling batch.
    pub number_samples: usize,
    /// Positive attempt count for each remaining variant set.
    pub maximum_sampling_attempts: usize,
    /// Ranking of rows with the same maximum coverage and selected membership pattern.
    pub sample_ranking: SampleRanking,
    /// Absolute allowance of raw physical inequalities.
    pub feasibility_tolerance: f64,
    /// Optional native operation controls and accepted-group history retention.
    pub work: GroupingOptions,
}

impl Default for RandomGroupingOptions {
    /// Use worst-case ranking, one shared tolerance, and no native work cap.
    fn default() -> Self {
        Self {
            number_samples: 10_000,
            maximum_sampling_attempts: 5,
            sample_ranking: SampleRanking::WorstCase,
            feasibility_tolerance: DEFAULT_FEASIBILITY_TOLERANCE,
            work: GroupingOptions::default(),
        }
    }
}

/// Configured sampler on a finite proposal envelope. Return exactly count finite in-envelope rows.
pub type GroupingSampler<'a> =
    dyn FnMut(&DesignBox, usize, &mut dyn RngCore) -> Result<Array2<f64>> + 'a;

/// Optional physical filter and sampler for one random grouping call.
#[derive(Default)]
pub struct RandomGroupingExecution<'a> {
    /// Inequality-only physical filter. A rejected row loses every membership.
    pub constraint: Option<&'a mut VariantConstraint<'a>>,
    /// Optional deterministic or custom sampler. None uses uniform convex interpolation.
    pub sampler: Option<&'a mut GroupingSampler<'a>>,
}

/// Sample coverage patterns after declared-domain and physical filtering.
/// Pattern order is coverage, frequency, best ranking, then original variant order.
pub fn random_compatible_groups<R: Rng>(
    regions: &[&dyn CandidateRegion],
    options: &RandomGroupingOptions,
    rng: &mut R,
    execution: &mut RandomGroupingExecution<'_>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<GroupingResult> {
    validate_feasibility_tolerance(options.feasibility_tolerance)?;
    options.work.validate()?;
    if options.number_samples == 0 || options.maximum_sampling_attempts == 0 {
        return Err(DesignOptError::InvalidInput(
            "random grouping sample and attempt counts must be positive".into(),
        ));
    }
    if !regions.is_empty() {
        validate_regions(regions)?;
    }
    let started = Instant::now();
    let mut diagnostics = FamilyDiagnostics::default();
    let mut labels = vec![None; regions.len()];
    let mut accepted = Vec::new();
    let mut remaining = (0..regions.len()).collect::<Vec<_>>();
    let mut termination = FamilyTermination::Complete;
    'cover: while !remaining.is_empty() {
        let envelope = all_inclusive_bounds(
            &remaining
                .iter()
                .map(|&i| regions[i].sampling_box().clone())
                .collect::<Vec<_>>(),
        )?;
        let mut found = None;
        for _ in 0..options.maximum_sampling_attempts {
            if cancellation.as_mut().is_some_and(|callback| callback()) {
                termination = FamilyTermination::Cancelled;
                break 'cover;
            }
            let cells = options
                .number_samples
                .checked_mul(remaining.len())
                .ok_or_else(|| {
                    DesignOptError::Numerical("random classification count overflow".into())
                })?;
            if options
                .work
                .maximum_classification_cells
                .is_some_and(|limit| cells > limit.saturating_sub(diagnostics.classification_cells))
            {
                termination = FamilyTermination::ClassificationLimit;
                break 'cover;
            }
            let samples = if let Some(sampler) = execution.sampler.as_mut() {
                sampler(&envelope, options.number_samples, rng)?
            } else {
                let mut samples = Array2::zeros((options.number_samples, envelope.dimension()));
                for mut row in samples.rows_mut() {
                    row.assign(&random_design(&envelope, rng));
                }
                samples
            };
            if samples.dim() != (options.number_samples, envelope.dimension())
                || samples.rows().into_iter().any(|row| {
                    row.iter().enumerate().any(|(i, &value)| {
                        !value.is_finite()
                            || value < envelope.lower()[i]
                            || value > envelope.upper()[i]
                    })
                })
            {
                return Err(DesignOptError::InvalidInput("sampler must return number_samples finite in-envelope rows of the requested width".into()));
            }
            let mut inside = Array2::from_elem((samples.nrows(), remaining.len()), false);
            let mut scores = Array2::zeros(inside.dim());
            for (column, &member) in remaining.iter().enumerate() {
                let classification = regions[member]
                    .classify(samples.view())
                    .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
                if classification.is_inside.len() != samples.nrows()
                    || classification.score.len() != samples.nrows()
                    || classification.score.iter().any(|value| value.is_nan())
                {
                    return Err(DesignOptError::Evaluation(
                        "random region classifications must have aligned non-NaN scores".into(),
                    ));
                }
                for row in 0..samples.nrows() {
                    inside[[row, column]] = classification.is_inside[row]
                        && classification.score[row] != f64::INFINITY
                        && samples.row(row).iter().enumerate().all(|(i, &value)| {
                            value >= regions[member].bounds().lower()[i]
                                && value <= regions[member].bounds().upper()[i]
                        });
                    scores[[row, column]] = classification.score[row];
                }
            }
            add_count(&mut diagnostics.classification_cells, cells)?;
            add_count(&mut diagnostics.pattern_checks, 1)?;
            if let Some(physical) = execution.constraint.as_mut() {
                for row in 0..samples.nrows() {
                    if !inside.row(row).iter().any(|&member| member) {
                        continue;
                    }
                    let residual = physical(samples.row(row))?;
                    add_count(&mut diagnostics.constraint_evaluations, 1)?;
                    if residual.iter().any(|value| value.is_nan()) {
                        return Err(DesignOptError::Evaluation(
                            "constraint_function must not contain NaN".into(),
                        ));
                    }
                    if residual
                        .iter()
                        .any(|&value| value > options.feasibility_tolerance)
                    {
                        inside.row_mut(row).fill(false);
                    }
                }
            }
            let mut patterns: BTreeMap<Vec<usize>, (usize, f64, usize)> = BTreeMap::new();
            for row in 0..samples.nrows() {
                let members = (0..remaining.len())
                    .filter(|&column| inside[[row, column]])
                    .collect::<Vec<_>>();
                if members.is_empty() {
                    continue;
                }
                let ranking = match options.sample_ranking {
                    SampleRanking::WorstCase => members
                        .iter()
                        .map(|&column| scores[[row, column]])
                        .fold(f64::NEG_INFINITY, f64::max),
                    SampleRanking::Cumulative => {
                        let values = Array2::from_shape_vec(
                            (1, members.len()),
                            members
                                .iter()
                                .map(|&column| scores[[row, column]])
                                .collect(),
                        )
                        .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
                        -score_deficits(values.view(), None)?.1[0].abs()
                    }
                };
                let entry = patterns.entry(members).or_insert((0, ranking, row));
                add_count(&mut entry.0, 1)?;
                if ranking < entry.1 {
                    entry.1 = ranking;
                    entry.2 = row;
                }
            }
            let mut best: Option<(Vec<usize>, usize, f64, usize)> = None;
            for (members, (frequency, score, row)) in patterns {
                if best.as_ref().is_none_or(|(previous, count, rank, _)| {
                    members.len() > previous.len()
                        || (members.len() == previous.len()
                            && (frequency > *count || (frequency == *count && score < *rank)))
                }) {
                    best = Some((members, frequency, score, row));
                }
            }
            if let Some((local, _, score, row)) = best {
                let members = local.iter().map(|&i| remaining[i]).collect::<Vec<_>>();
                let selected = members.iter().map(|&i| regions[i]).collect::<Vec<_>>();
                let bounds = common_bounds(&selected)?.ok_or_else(|| {
                    DesignOptError::Evaluation(
                        "region accepted a selected witness outside its membership box".into(),
                    )
                })?;
                let point = samples.row(row).to_owned();
                if point
                    .iter()
                    .enumerate()
                    .any(|(i, &value)| value < bounds.lower()[i] || value > bounds.upper()[i])
                {
                    return Err(DesignOptError::Evaluation(
                        "region accepted a selected witness outside its membership box".into(),
                    ));
                }
                let mut result =
                    unavailable_common(SearchOutcome::Feasible, Some(bounds), "sampled-witness");
                result.design = Some(point);
                result.score = Some(score);
                found = Some((members, result));
                break;
            }
        }
        let Some((members, result)) = found else {
            return Err(DesignOptError::Evaluation(
                "random grouping did not find a sample in any remaining region".into(),
            ));
        };
        for &member in &members {
            labels[member] = Some(accepted.len());
        }
        accepted.push(result);
        remaining.retain(|member| !members.contains(member));
    }
    diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    let mut result = assemble_grouping(
        &labels,
        accepted,
        termination,
        diagnostics,
        options.work.retain_history,
        Vec::new(),
    )?;
    result.proposal_support_complete = Some(
        regions
            .iter()
            .all(|region| region.membership_box().is_some()),
    );
    Ok(result)
}

/// One explicitly checked commonality pattern with its tri-state evidence.
#[derive(Debug, Clone, Serialize)]
pub struct CommonalityEntry {
    pub pattern: Vec<bool>,
    pub evidence: CommonDesignResult,
}

/// Commonality validation prefix. Unresolved searches remain eligible for larger groups.
#[derive(Debug, Clone, Serialize)]
pub struct CommonalityValidationResult {
    pub entries: Vec<CommonalityEntry>,
    pub patterns: Vec<Vec<bool>>,
    pub designs: Vec<Array1<f64>>,
    pub lower_bounds: Vec<Array1<f64>>,
    pub upper_bounds: Vec<Array1<f64>>,
    pub failed_patterns: Vec<Vec<bool>>,
    pub unresolved_patterns: Vec<Vec<bool>>,
    pub complete: bool,
    pub stop_reason: FamilyStopReason,
    pub number_evaluations: usize,
    pub number_pruned: usize,
    pub next_pattern: Vec<Vec<bool>>,
    pub termination: FamilyTermination,
    pub diagnostics: FamilyDiagnostics,
    pub subset_results: Vec<SubsetResult>,
}

/// Validate subsets in increasing cardinality and return the first unprocessed row after a budget stop.
/// Supplied patterns preserve caller order. Automatic validation grows witnessed and unresolved rows.
pub fn validate_component_commonality<R: Rng>(
    regions: &[&dyn CandidateRegion],
    patterns: Option<&[Vec<bool>]>,
    common: &CommonDesignOptions,
    options: &GroupingOptions,
    rng: &mut R,
    execution: &mut GroupingExecution<'_>,
    mut cancellation: Option<&mut dyn FnMut() -> bool>,
) -> Result<CommonalityValidationResult> {
    common.validate()?;
    options.validate()?;
    if !regions.is_empty() {
        validate_regions(regions)?;
    }
    if let Some(patterns) = patterns {
        validate_patterns(patterns, regions.len())?;
    }
    let started = Instant::now();
    let mut search = SubsetSearch {
        regions,
        common,
        options,
        execution,
        rng,
        memo: SearchMemo::default(),
        diagnostics: FamilyDiagnostics::default(),
        termination: FamilyTermination::Complete,
    };
    let mut result = CommonalityValidationResult {
        entries: Vec::new(),
        patterns: Vec::new(),
        designs: Vec::new(),
        lower_bounds: Vec::new(),
        upper_bounds: Vec::new(),
        failed_patterns: Vec::new(),
        unresolved_patterns: Vec::new(),
        complete: true,
        stop_reason: FamilyStopReason::Completed,
        number_evaluations: 0,
        number_pruned: 0,
        next_pattern: Vec::new(),
        termination: FamilyTermination::Complete,
        diagnostics: FamilyDiagnostics::default(),
        subset_results: Vec::new(),
    };
    let mut current = patterns.map_or_else(
        || {
            (0..regions.len())
                .map(|i| (0..regions.len()).map(|j| i == j).collect())
                .collect::<Vec<Vec<bool>>>()
        },
        |rows| rows.to_vec(),
    );
    while !current.is_empty() {
        let mut grow = Vec::new();
        for pattern in current {
            let members = pattern
                .iter()
                .enumerate()
                .filter_map(|(i, &active)| active.then_some(i))
                .collect::<Vec<_>>();
            if search.memo.failed_superset(&members) {
                add_count(&mut result.number_pruned, 1)?;
                add_count(&mut search.diagnostics.failed_superset_prunes, 1)?;
                continue;
            }
            if options
                .evaluation_budget
                .is_some_and(|limit| result.number_evaluations >= limit)
            {
                result.next_pattern.push(pattern);
                search.termination = FamilyTermination::CommonDesignLimit;
                break;
            }
            let Some(evidence) = search.evaluate(&members, &mut cancellation)? else {
                result.next_pattern.push(pattern);
                break;
            };
            add_count(&mut result.number_evaluations, 1)?;
            match evidence.outcome {
                SearchOutcome::Feasible => {
                    result.patterns.push(pattern.clone());
                    result
                        .designs
                        .push(evidence.design.clone().expect("verified witness exists"));
                    let bounds = evidence
                        .bounds
                        .as_ref()
                        .expect("verified witness has bounds");
                    result.lower_bounds.push(bounds.lower().clone());
                    result.upper_bounds.push(bounds.upper().clone());
                    grow.push(pattern.clone());
                }
                SearchOutcome::CertifiedInfeasible => result.failed_patterns.push(pattern.clone()),
                SearchOutcome::SearchMiss => {
                    result.unresolved_patterns.push(pattern.clone());
                    grow.push(pattern.clone());
                }
            }
            result.entries.push(CommonalityEntry { pattern, evidence });
        }
        if !result.next_pattern.is_empty() || patterns.is_some() || grow.is_empty() {
            break;
        }
        current = increase_binary_cardinality(&grow)?;
    }
    result.termination = search.termination;
    result.stop_reason = stop_reason(search.termination);
    result.complete = result.next_pattern.is_empty();
    search.diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
    result.diagnostics = search.diagnostics;
    result.subset_results = search.memo.results();
    Ok(result)
}

/// Return the documented method name as data, without native enum-tag normalization.
fn clique_method_name(method: CliqueSelectionMethod) -> &'static str {
    match method {
        CliqueSelectionMethod::Auto => "auto",
        CliqueSelectionMethod::RepeatSearch => "repeat-search",
        CliqueSelectionMethod::DepthLevel => "depth-level",
        CliqueSelectionMethod::PureBacktracking => "pure-backtracking",
    }
}
