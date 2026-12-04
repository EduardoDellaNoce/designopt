//! Group witnessed subsets and retain explicit unresolved coverage and operation counts.
//!
//! Clique grouping records each pair of variants as witnessed, unresolved, or certified impossible.
//! Pairwise feasibility does not prove that a larger group is feasible, so every accepted group needs a
//! verified joint witness. Unresolved pairs stay eligible, because a search miss proves nothing.
//! The clique methods differ in how they retry after a failed joint search. None certifies a minimum cover.
//!
//! Each call keeps a memo of conclusive subsets. A verified witness or a certified emptiness is reused,
//! and a certified empty subset also rejects every superset, because a superset of an empty
//! intersection is empty. Search misses are retried by default, because a retry can succeed.
//!
//! Random grouping samples the proposal envelope and counts which regions accept each row after the
//! domain and physical filters. The pattern with the largest coverage wins. Commonality validation grows
//! subsets in increasing cardinality, so certified failures prune their supersets before they are searched.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::common::{
    PoolClassifications, SearchReuse, VariantScoring, caller_rows, check_linear_row_width,
    check_variant_weights, classify_common_rows, find_common_design_reusing, member_weights,
    unavailable_common, validate_variant_scoring,
};
use super::verification::linear_check;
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
#[serde(rename_all = "kebab-case")]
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

impl CliqueSelectionMethod {
    /// Return the hyphenated name that DesignOptPy also uses: `auto`, `repeat-search`, `depth-level`,
    /// or `pure-backtracking`. It equals the serde name of the variant.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::RepeatSearch => "repeat-search",
            Self::DepthLevel => "depth-level",
            Self::PureBacktracking => "pure-backtracking",
        }
    }

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return None for an unsupported name.
    /// Accept the four names of `as_str`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(
            name,
            ["auto", "repeat-search", "depth-level", "pure-backtracking"]
        ) {
            Some("auto") => Some(Self::Auto),
            Some("repeat-search") => Some(Self::RepeatSearch),
            Some("depth-level") => Some(Self::DepthLevel),
            Some("pure-backtracking") => Some(Self::PureBacktracking),
            _ => None,
        }
    }
}

/// Operation-wide grouping controls, separate from score-solver controls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupingOptions {
    /// Maximum actual common-design finder calls. Memo hits and proof prunes consume no calls.
    pub evaluation_budget: Option<usize>,
    /// Keep accepted group search records in addition to conclusive subset summaries.
    pub retain_history: bool,
    /// Largest automatic repeat-search problem size.
    pub auto_repeat_search_maximum_variants: usize,
    /// Largest automatic depth-level problem size.
    pub auto_depth_level_maximum_variants: usize,
    /// Reuse the answer of a subset that ended as a search miss when the same call asks for it again.
    /// Default false: a search miss is retried, because a retry can find a witness with differential
    /// evolution, a caller optimizer or finder, or stateful callbacks. True removes these retries, so it
    /// reduces search thoroughness. It saves one complete search per repeated request. A reused miss
    /// counts as a cache hit. Misses stay out of `subset_results` and never prune a superset, because a
    /// miss is not a proof.
    #[serde(default)]
    pub reuse_search_misses: bool,
}

impl Default for GroupingOptions {
    /// Use no operation budget and select the documented 8/30 automatic method thresholds.
    fn default() -> Self {
        Self {
            evaluation_budget: None,
            retain_history: false,
            auto_repeat_search_maximum_variants: 8,
            auto_depth_level_maximum_variants: 30,
            reuse_search_misses: false,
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
    /// Linear-program evidence of subsets whose search ended as a miss. The program reads only the
    /// regions, their common bounds, the caller rows, and the tolerance, so a repeat gives the same evidence.
    miss_programs: BTreeMap<Vec<usize>, PolyhedralEvidence>,
    /// Complete search-miss answers, kept only with `GroupingOptions::reuse_search_misses`.
    misses: BTreeMap<Vec<usize>, CommonDesignResult>,
    /// Classifications of the known designs and retained rows by region, shared by every subset search.
    pool: PoolClassifications,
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
    /// Order: stored conclusive answer, certified-subset prune, stored miss (only with
    /// `reuse_search_misses`), budget test, then a new search that can reuse stored evidence.
    /// A certified result can also store the empty core of its certificate.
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
                CommonDesignReason::CertifiedInfeasibleSubset,
            );
            self.memo.store(members, &result);
            return Ok(Some(result));
        }
        if self.options.reuse_search_misses
            && let Some(result) = self.memo.misses.get(members)
        {
            add_count(&mut self.diagnostics.cache_hits, 1)?;
            return Ok(Some(result.clone()));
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
        let common = self.common;
        // The call holds one weight per product variant; this subset scores its members only.
        let weights = member_weights(common.variant_score_weights.as_ref(), members);
        let mut result = if let Some(finder) = self.execution.finder.as_mut() {
            finder(&selected)?
        } else {
            find_common_design_reusing(
                &selected,
                common,
                self.rng,
                &mut self.execution.common,
                cancellation
                    .as_mut()
                    .map(|callback| &mut **callback as &mut dyn FnMut() -> bool),
                SearchReuse {
                    linear_program: self.memo.miss_programs.get(members),
                    pool: Some((&mut self.memo.pool, members)),
                    member_weights: weights.clone(),
                },
            )?
        };
        // This call counts the search and its miss itself, so the finder's own counts of both never enter.
        let mut counts = result.diagnostics.clone();
        counts.common_design_searches = 0;
        counts.search_misses = 0;
        merge_diagnostics(&mut self.diagnostics, &counts)?;
        add_count(&mut self.diagnostics.common_design_searches, 1)?;
        if result.outcome == SearchOutcome::Feasible {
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
                &mut VariantScoring {
                    use_variant_score: common.use_variant_score,
                    policy: common.variant_score_policy,
                    weights: weights.as_ref().map(|values| values.view()),
                    scorers: &mut self.execution.common.variant_scorers,
                },
            )?;
            add_count(&mut self.diagnostics.classification_cells, selected.len())?;
            if !inside[0] {
                return Err(DesignOptError::Evaluation(
                    "common_design finder witness violates membership".into(),
                ));
            }
            if linear_check(
                design.view(),
                common.linear_inequalities.as_ref(),
                common.linear_equalities.as_ref(),
                common.feasibility_tolerance,
            )
            .0
            .is_some()
            {
                return Err(DesignOptError::Evaluation(
                    "common_design finder witness violates the linear rows".into(),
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
        // A claimed witness that fails verification returned an error above, so this outcome is the
        // finder's outcome. A cancelled search without a witness also counts: it decided nothing.
        if result.outcome == SearchOutcome::SearchMiss {
            add_count(&mut self.diagnostics.search_misses, 1)?;
        }
        self.memo.store(members, &result);
        if result.outcome == SearchOutcome::SearchMiss
            && result.termination != FamilyTermination::Cancelled
        {
            if let Some(evidence) = &result.linear_program {
                self.memo
                    .miss_programs
                    .insert(members.to_vec(), evidence.clone());
            }
            if self.options.reuse_search_misses {
                self.memo.misses.insert(members.to_vec(), result.clone());
            }
        }
        if result.outcome == SearchOutcome::CertifiedInfeasible {
            self.certify_empty_core(members, &result)?;
        }
        self.diagnostics.cache_entries = self.memo.answers.len();
        if result.termination == FamilyTermination::Cancelled {
            self.termination = result.termination;
        }
        Ok(Some(result))
    }

    /// Store the empty core of a linear-program certificate as its own certified subset.
    ///
    /// A basic program solution has at most `d + 1` rows with a positive multiplier, so few regions can
    /// carry the proof of a large subset. When these regions form a smaller subset, this step tests that
    /// subset with its own common bounds. Its box is larger, so the first certificate does not transfer by
    /// itself. A passing certificate is a proof, so the core joins the memo as certified infeasible, and
    /// `failed_superset` then prunes each of its supersets without a search. A core that the program
    /// does not certify stores nothing. A core with a stored answer or a stored missed program is skipped.
    fn certify_empty_core(&mut self, members: &[usize], result: &CommonDesignResult) -> Result<()> {
        let Some(positions) = result
            .linear_program
            .as_ref()
            .and_then(|evidence| evidence.core.as_ref())
        else {
            return Ok(());
        };
        if positions.is_empty() || positions.len() >= members.len() {
            return Ok(());
        }
        let core = positions
            .iter()
            .map(|&position| members[position])
            .collect::<Vec<_>>();
        if self.memo.answers.contains_key(&core)
            || self.memo.failed_superset(&core)
            || self.memo.miss_programs.contains_key(&core)
        {
            return Ok(());
        }
        let selected = core.iter().map(|&i| self.regions[i]).collect::<Vec<_>>();
        let Some(bounds) = common_bounds(&selected)? else {
            return Ok(());
        };
        let evidence = polyhedral_intersection_with_equalities(
            &selected,
            &bounds,
            caller_rows(self.common)?.as_deref(),
            self.common.linear_equalities.as_ref(),
            self.common.feasibility_tolerance,
        )?;
        add_count(&mut self.diagnostics.linear_program_tests, 1)?;
        if evidence.outcome == PolyhedralOutcome::Empty {
            let mut core_result = unavailable_common(
                SearchOutcome::CertifiedInfeasible,
                Some(bounds),
                CommonDesignReason::LinearProgramCertificate,
            );
            core_result.diagnostics.linear_program_tests = 1;
            core_result.linear_program = Some(evidence);
            self.memo.store(&core, &core_result);
        }
        Ok(())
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

/// Reject the variant-score inputs of a grouping call before any model work.
///
/// The rules of `validate_variant_scoring` apply. `common.variant_score_weights` holds one entry for every
/// product variant or one entry per product variant; each subset search uses the entries of its members.
fn validate_grouping_variant_scoring(
    regions: &[&dyn CandidateRegion],
    common: &CommonDesignOptions,
    execution: &GroupingExecution<'_>,
) -> Result<()> {
    validate_variant_scoring(
        common.use_variant_score,
        common.custom_variant_score(),
        &execution.common,
    )?;
    check_variant_weights(
        common
            .variant_score_weights
            .as_ref()
            .map(|weights| weights.view()),
        Some(regions.len()),
    )
}

/// Build a witnessed clique cover, preserving unresolved edges and honest partial coverage.
/// Budget counts actual finder calls. Pairwise feasibility alone never certifies a full group.
///
/// `common.variant_score_weights` takes one weight per product variant (or one for all). Each subset
/// search and each finder witness check uses the weights of its members, in member order, with the rules
/// of `common.variant_score_policy` and the callbacks of `execution.common.variant_scorers`.
///
/// Input errors (`InvalidInput`) occur before any search or finder call. They include the errors of
/// `CommonDesignOptions::validate` and `GroupingOptions::validate`, and `"linear rows need one column per
/// design coordinate"` when `common.linear_inequalities` or `common.linear_equalities` has another column
/// count than the regions. The width check also applies with a caller finder, whose witness check uses these rows.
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
        // A caller finder bypasses the width check of the common-design search, so it runs here.
        check_linear_row_width(common, validate_regions(regions)?)?;
    }
    validate_grouping_variant_scoring(regions, common, execution)?;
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
    search.diagnostics.requested_method = Some(requested);
    search.diagnostics.selected_method = (!regions.is_empty()).then_some(method);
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
///
/// Inputs: regions of one width, sampling and ranking options, a random generator, an optional
/// physical filter and sampler, and an optional cancellation predicate. Output: a witnessed cover.
/// Each sampling attempt classifies its rows in every remaining region. It then visits the member
/// counts of the rows from the highest down. For one count it calls the physical filter for those rows
/// in row order, and the first count with a passing row selects the group. A row of a lower count
/// cannot win, because a pattern with fewer members never ranks first, so the filter does not see it.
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
            // Visit the coverage levels from the highest member count down. The selection prefers the
            // largest pattern, so a row whose member count is below the winning count cannot change the
            // selected group or its witness. The physical callback therefore runs only for the rows of the
            // visited levels, and the first level with a physically feasible row decides. A rejected row
            // loses every membership, exactly as when every row is filtered before the patterns are counted.
            let counts = (0..samples.nrows())
                .map(|row| inside.row(row).iter().filter(|&&member| member).count())
                .collect::<Vec<_>>();
            let mut levels = counts
                .iter()
                .copied()
                .filter(|&count| count > 0)
                .collect::<Vec<_>>();
            levels.sort_unstable_by(|a, b| b.cmp(a));
            levels.dedup();
            let mut patterns: BTreeMap<Vec<usize>, (usize, f64, usize)> = BTreeMap::new();
            for level in levels {
                for row in (0..samples.nrows()).filter(|&row| counts[row] == level) {
                    if let Some(physical) = execution.constraint.as_mut() {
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
                            continue;
                        }
                    }
                    let members = (0..remaining.len())
                        .filter(|&column| inside[[row, column]])
                        .collect::<Vec<_>>();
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
                if !patterns.is_empty() {
                    break;
                }
            }
            // Every pattern of the decisive level has the same size, so the size test never decides here.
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
                let mut result = unavailable_common(
                    SearchOutcome::Feasible,
                    Some(bounds),
                    CommonDesignReason::SampledWitness,
                );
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
///
/// The variant-score weights follow the member-weight rule of `clique_compatible_groups`, and so do the
/// input errors, the width check of the linear rows included.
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
        // A caller finder bypasses the width check of the common-design search, so it runs here.
        check_linear_row_width(common, validate_regions(regions)?)?;
    }
    validate_grouping_variant_scoring(regions, common, execution)?;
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
