//! The component trimming search, with optional custom rankings and a custom whole trimmer.
//!
//! One loop serves [`trim_components`](crate::components::trim_components) and
//! [`trim_components_with_strategies`], so both follow the same pass rules.
//!
//! Four choices are independent. A whole trimmer replaces the trimming algorithm.
//! A cut ranker, a component ranker, and a pass ranker replace three selection decisions inside the
//! built-in algorithm: the best proposal within one component, the best component among their best
//! proposals, and the best complete exclusion-order and anchor pass. A ranker does not replace the whole trimmer.
//! Rankings compare finite vectors lexicographically. Larger values win; exact ties keep the
//! earlier proposal, component, or pass. The order is deterministic for given geometry, evidence, controls, and generator state.
//!
//! Measures are lazy. The first measure read of a diagnostic builds and measures its trial geometry.
//! Later reads of the same diagnostic reuse that observation. No measure survives a different proposal,
//! pass, or call, so a measure belongs to one concrete trial only. The default sample-count rankers request no trial measures.
//! Selection always applies the chosen cut again and checks the actual membership and whole-set containment.
//! An available trial never stands in for an unavailable final application.
//!
//! An unavailable trial drops only its proposal, and the regions stay valid. A skipped proposal gives no
//! completion certificate, so a dropped proposal makes the search incomplete. A rank-deficient hull trial is
//! different. Its inside rows cannot span a full-dimensional hull, so they describe a point, a segment, or
//! another set of zero measure. A hull region cannot represent that set, and its zero measure can never make
//! it the best proposal. The search therefore rejects the trial as a candidate and stays complete. A
//! degenerate failure on full-rank rows, such as a construction tolerance, is a real failure and drops its
//! proposal. Proposal generation, evidence refresh, and the selected update keep their failures.
//!
//! Custom rankers and dynamic regions can observe every call, so they disable the prefix replay of
//! anchored passes and the shared exact-proposal store. This keeps their observable call sequence.
//! Results do not depend on these stores.
//!
//! Whole-trimmer callbacks do not supply authoritative membership or containment evidence.
//! So the search checks the returned geometry itself and reclassifies the original rows without model calls.
//! Finite sample agreement alone never proves containment. A rounded distance within a tolerance is not a proof.
//! An unavailable proof keeps the input geometry and reports its status.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::components::{
    ComponentCutRanking, ComponentCutRecord, ComponentLayout, ComponentTrimResult,
    ComponentTrimStatus, ComponentTrimmingOptions,
};
use crate::models::TrimmingTimings;
use crate::{BoxOrdering, TrimmingPasses, trimming_order_with};
use designopt_core::parallel::map_ordered;
use designopt_core::{DesignOptError, Result};
use designopt_regions::{
    CandidateRegion, ConvexHullRegion, DynamicWorkEvidence, GeometryStatus, GeometryWorkPolicy,
    MeasureEstimate, PlanarCut, PreparedTrimmingTrials, Region, RegionCut, RegionError,
    RegionResult, SharedHullTrials, TrialMembershipRule, TrimmingProposal, estimate_measure,
    geometry_is_subset,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::RngCore;
use serde::Serialize;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    rc::Rc,
    time::Instant,
};

/// Error of a strategy callback: a callback failure or an explicitly unavailable geometric observation.
#[derive(Debug, Clone)]
pub enum ComponentStrategyError {
    /// A caller error. The search returns it unchanged, with its variant and message.
    Callback(DesignOptError),
    /// The geometry of this candidate is unavailable. The search omits the candidate and is then incomplete.
    GeometryUnavailable(GeometryStatus),
}

/// Result of a strategy callback or a lazy measure read.
pub type ComponentStrategyResult<T> = std::result::Result<T, ComponentStrategyError>;

impl From<DesignOptError> for ComponentStrategyError {
    /// Preserve a caller error without converting it into missing geometry.
    fn from(error: DesignOptError) -> Self {
        Self::Callback(error)
    }
}

impl From<RegionError> for ComponentStrategyError {
    /// Retain unavailable statuses and map invalid input or provider failure to shared errors.
    fn from(error: RegionError) -> Self {
        match error {
            RegionError::GeometryUnavailable { status, .. } => Self::GeometryUnavailable(status),
            RegionError::SamplingLimit { .. } => {
                Self::GeometryUnavailable(GeometryStatus::WorkLimit)
            }
            RegionError::InvalidInput(message) => {
                Self::Callback(DesignOptError::InvalidInput(message))
            }
            RegionError::CallbackFailure { operation, message } => {
                Self::Callback(DesignOptError::Evaluation(format!(
                    "region callback {operation} failed: {message}"
                )))
            }
        }
    }
}

/// Work facts that a whole trimmer reports. `None` is unavailable, never zero work.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ComponentExternalWork {
    /// Complete order and anchor passes. Required when `maximum_passes` is set.
    pub passes_completed: Option<usize>,
    /// Region constructions.
    pub candidates_evaluated: Option<usize>,
    /// Whether the trimmer completed its configured search. Required when `maximum_passes` is set.
    pub search_complete: Option<bool>,
    /// Additional opaque work. A missing record does not assert zero internal work.
    pub provider_work: Option<DynamicWorkEvidence>,
}

/// Work counts of one trimming call. These are records: no count stops the search.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ComponentStrategyWork {
    /// Complete built-in order and anchor passes.
    pub passes_completed: usize,
    /// Proposal descriptions actually returned by region operations.
    pub proposals_generated: usize,
    /// Proposal descriptions actually examined.
    pub proposals_considered: usize,
    /// Trial region constructions, including a hull fit inside its membership helper.
    pub trial_regions: usize,
    /// Final region constructions: one per accepted cut of a box or dynamic region, one per accepted hull cut
    /// whose membership came from a helper, and one per planar or corner update.
    /// A hull cut whose membership came from its trial region keeps that region, because a hull trial and its
    /// final update are the same refit. It adds no final construction.
    pub final_regions: usize,
    /// Actual measure requests. Repeated reads of one diagnostic do not add requests.
    pub measure_requests: usize,
    /// Measure requests made while ranking trials. Final output measures are separate.
    pub trial_measure_requests: usize,
    /// Whole-set containment proof requests.
    pub containment_queries: usize,
    /// Calls to supplied cut, component, or pass rankers.
    pub ranking_calls: usize,
    /// Internal work of the callbacks. The counters above cover the operations of the search only.
    pub callback_internal_work: Option<DynamicWorkEvidence>,
    /// One optional work observation per containment proof of a provider. Unreported internal work remains None.
    pub provider_operations: Vec<Option<DynamicWorkEvidence>>,
    /// Whole-trimmer reported work. None means the built-in search ran directly.
    pub external: Option<ComponentExternalWork>,
    /// Distinct unavailable geometry reasons in encounter order. A proposal with such a reason is dropped.
    pub unavailable: Vec<GeometryStatus>,
}

/// Prepared full-design evidence of one trimming call.
///
/// A viable row is acceptable and useful. Viable rows guide the ranking, and protected rows must stay inside.
#[derive(Clone, Copy)]
pub struct ComponentTrimmingInput<'a> {
    /// Frozen source regions in component order.
    pub regions: &'a [Region],
    /// Complete disjoint coordinate layout. A layout from `ComponentLayout::new_partial` is an input error.
    pub layout: &'a ComponentLayout,
    /// Finite full designs, one row per sample.
    pub samples: ArrayView2<'a, f64>,
    /// Authoritative acceptability labels, one per sample.
    pub acceptable: ArrayView1<'a, bool>,
    /// Authoritative usefulness labels, one per sample.
    pub useful: ArrayView1<'a, bool>,
    /// Exclusion-order scores, one per sample. Infinite values are allowed; NaN is not.
    pub scores: ArrayView1<'a, f64>,
    /// Extra protected rows, or `None` for no extra protection. Every true row must initially be inside the
    /// region product.
    pub protected: Option<ArrayView1<'a, bool>>,
}

/// Nonnegative component and product measures from one lazy observation.
#[derive(Debug, Clone, Copy)]
pub struct ComponentStrategyMeasures {
    /// Measure of the proposed component, or the product for a complete-pass diagnostic.
    pub component: f64,
    /// Full unweighted product measure.
    pub total: f64,
    /// Product measure multiplied by sampled useful fraction.
    pub weighted: f64,
}

/// Sample counts of one cut proposal, with lazy measures.
///
/// The first measure read builds and measures the trial geometry; later reads reuse that observation.
/// The product is the Cartesian product of the component regions.
pub struct ComponentCutDiagnostic<'a> {
    /// Zero-based component index.
    pub component: usize,
    /// Rejected full-design target row.
    pub target: usize,
    /// Protected anchor for this pass, if any.
    pub anchor: Option<usize>,
    /// Defining cut, including an opaque provider description when applicable.
    pub cut: &'a RegionCut,
    /// Joint viable rows retained after this proposal.
    pub viable_inside: usize,
    /// Requested rejected rows remaining inside the product.
    pub excluded_inside: usize,
    /// Rejected rows removed from the product.
    pub excluded_removed: usize,
    /// Nonexcluded rows retained by the product.
    pub nonexcluded_inside: usize,
    /// Viable rows inside this component alone.
    pub component_viable_inside: usize,
    /// Rejected rows removed by this component alone.
    pub component_excluded_removed: usize,
    /// Nonexcluded rows inside this component alone.
    pub component_nonexcluded_inside: usize,
    viable_samples: ArrayView2<'a, f64>,
    viable_rows: Array1<bool>,
    viable_volume_cache: Option<Result<f64>>,
    load: &'a mut dyn FnMut() -> ComponentStrategyResult<ComponentStrategyMeasures>,
}

impl ComponentCutDiagnostic<'_> {
    /// Return the retained viable volume estimate, computed once per diagnostic without a geometry call.
    ///
    /// The estimate is the volume of the bounding box of the viable rows, times the fraction of the rows in
    /// that box that are viable. An empty or single-point viable set has zero volume. A final overflow
    /// gives positive infinity, and a final underflow gives zero.
    pub fn viable_volume(&mut self) -> ComponentStrategyResult<f64> {
        if self.viable_volume_cache.is_none() {
            self.viable_volume_cache = Some(crate::components::viable_box_volume(
                self.viable_samples,
                &self.viable_rows,
            ));
        }
        self.viable_volume_cache
            .as_ref()
            .expect("viable volume initialized")
            .clone()
            .map_err(ComponentStrategyError::Callback)
    }

    /// Return the finite nonnegative measure of the trial component. The first read measures the trial.
    ///
    /// # Errors
    ///
    /// `GeometryUnavailable` when the trial or its measure is unavailable, and `Callback` for a provider error.
    pub fn component_measure(&mut self) -> ComponentStrategyResult<f64> {
        Ok((self.load)()?.component)
    }
    /// Return the finite nonnegative measure of the trial product, from the same observation.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::component_measure`].
    pub fn total_measure(&mut self) -> ComponentStrategyResult<f64> {
        Ok((self.load)()?.total)
    }
    /// Return the product measure times the sampled useful fraction, from the same observation.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::component_measure`].
    pub fn weighted_measure(&mut self) -> ComponentStrategyResult<f64> {
        Ok((self.load)()?.weighted)
    }
}

/// An accepted cut in one complete pass.
#[derive(Debug, Clone)]
pub struct ComponentPassCut {
    /// Zero-based changed component.
    pub component: usize,
    /// Rejected full-design row targeted by this cut.
    pub target: usize,
    /// Protected pass anchor, if any.
    pub anchor: Option<usize>,
    /// Actual selected cut, including an opaque frozen description when applicable.
    pub cut: RegionCut,
}

/// Sample counts and geometry of one complete pass, with a lazy measure local to this pass.
pub struct ComponentPassDiagnostic<'a> {
    /// Zero-based pass index in actual execution order.
    pub pass: usize,
    /// Protected anchor, if any.
    pub anchor: Option<usize>,
    /// Retained viable population.
    pub viable_inside: usize,
    /// Rejected rows remaining inside.
    pub excluded_inside: usize,
    /// Retained nonexcluded population.
    pub nonexcluded_inside: usize,
    /// Actual observed product-membership labels.
    pub is_inside: ArrayView1<'a, bool>,
    /// Candidate geometry of this pass in component order. Planar and corner regions hold trial updates.
    pub regions: &'a [Region],
    /// Accepted cuts for this candidate pass, in application order.
    pub cuts: &'a [ComponentPassCut],
    viable_samples: ArrayView2<'a, f64>,
    viable_rows: Array1<bool>,
    viable_volume_cache: Option<Result<f64>>,
    load: &'a mut dyn FnMut() -> ComponentStrategyResult<ComponentStrategyMeasures>,
}

impl ComponentPassDiagnostic<'_> {
    /// Return the retained viable volume estimate, computed once per diagnostic without a geometry call.
    ///
    /// The estimate is the volume of the bounding box of the viable rows, times the fraction of the rows in
    /// that box that are viable. An empty or single-point viable set has zero volume. A final overflow
    /// gives positive infinity, and a final underflow gives zero.
    pub fn viable_volume(&mut self) -> ComponentStrategyResult<f64> {
        if self.viable_volume_cache.is_none() {
            self.viable_volume_cache = Some(crate::components::viable_box_volume(
                self.viable_samples,
                &self.viable_rows,
            ));
        }
        self.viable_volume_cache
            .as_ref()
            .expect("viable volume initialized")
            .clone()
            .map_err(ComponentStrategyError::Callback)
    }

    /// Return the finite nonnegative measure of the region product of this pass, measured once per pass.
    ///
    /// # Errors
    ///
    /// `GeometryUnavailable` when the pass geometry or its measure is unavailable, and `Callback` for a
    /// provider error.
    pub fn total_measure(&mut self) -> ComponentStrategyResult<f64> {
        Ok((self.load)()?.total)
    }
}

/// Rank one proposal with a nonempty finite vector. Larger vectors win lexicographically.
///
/// An empty or nonfinite vector is an input error.
pub type ComponentCutRanker<'a> =
    dyn FnMut(&mut ComponentCutDiagnostic<'_>) -> ComponentStrategyResult<Vec<f64>> + 'a;
/// Rank one complete pass with a nonempty finite vector. Exact ties keep the earlier pass.
pub type ComponentPassRanker<'a> =
    dyn FnMut(&mut ComponentPassDiagnostic<'_>) -> ComponentStrategyResult<Vec<f64>> + 'a;

/// Independent custom rankings. A `None` field keeps the built-in ranking of that decision.
#[derive(Default)]
pub struct ComponentRankingStrategies<'a> {
    /// Rank proposals within each component.
    pub cut: Option<&'a mut ComponentCutRanker<'a>>,
    /// Rank each component's best available proposal.
    pub component: Option<&'a mut ComponentCutRanker<'a>>,
    /// Rank complete order/anchor passes.
    pub pass: Option<&'a mut ComponentPassRanker<'a>>,
}

/// Input of a whole trimmer. Orders and numerical controls are checked before the call.
pub struct ComponentTrimmerRequest<'a> {
    /// Source evidence. The trimmer cannot replace its labels.
    pub input: ComponentTrimmingInput<'a>,
    /// Complete local exclusion orders, translated to full-design row indices.
    pub orders: &'a [Vec<usize>],
}

/// Geometry returned by a whole trimmer.
///
/// The search never accepts membership or count claims from it. It checks the domains, whole-set
/// containment, and protected rows itself.
pub struct ComponentTrimmerOutput {
    /// One candidate region per component, with unchanged domains.
    pub candidate_regions: Vec<Region>,
    /// Reported work and completion. The search checks the geometry whatever this reports.
    pub work: ComponentExternalWork,
}

/// A custom whole-trimming algorithm. It needs neither `Send` nor `Sync`.
///
/// Closures with the signature of [`ComponentWholeTrimmer::trim`] implement it.
pub trait ComponentWholeTrimmer {
    /// Return candidate geometry from prepared evidence, checked controls, and the explicit generator.
    ///
    /// The search then proves containment and classifies the samples without calling a model.
    ///
    /// # Errors
    ///
    /// Any error of the algorithm. The search returns a `Callback` error unchanged.
    fn trim(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        controls: &mut ComponentTrimmingControls<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput>;
}

impl<F> ComponentWholeTrimmer for F
where
    F: FnMut(
        &ComponentTrimmerRequest<'_>,
        &mut ComponentTrimmingControls<'_, '_>,
        &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput>,
{
    /// Call the closure with the same checked request and controls.
    fn trim(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        controls: &mut ComponentTrimmingControls<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput> {
        self(request, controls, rng)
    }
}

/// Controls of a whole trimmer: the original trim options and the rankers of the built-in algorithm.
///
/// Read the options through [`Self::options`]. The trimmer cannot replace them, as this example shows:
///
/// ```compile_fail
/// use designopt_sso::component_strategies::ComponentTrimmingControls;
/// use designopt_sso::components::ComponentTrimmingOptions;
/// fn replace_options(controls: &mut ComponentTrimmingControls<'_, '_>,
///                    replacement: &'static ComponentTrimmingOptions) {
///     controls.options = replacement;
/// }
/// ```
pub struct ComponentTrimmingControls<'a, 'b> {
    /// Original trim options, including pass, measure, and geometry controls.
    options: &'a ComponentTrimmingOptions,
    rankings: &'a mut ComponentRankingStrategies<'b>,
    tracker: &'a mut Tracker,
}

impl ComponentTrimmingControls<'_, '_> {
    /// Borrow the original trim options.
    pub fn options(&self) -> &ComponentTrimmingOptions {
        self.options
    }

    /// Run the built-in algorithm with these same controls and rankers, and return its geometry and work.
    ///
    /// A trimmer can call this to wrap or post-process the built-in search. No model evaluator runs here.
    /// Unavailable geometry is no error: the input regions return, and the work reports an incomplete search.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for misaligned evidence, invalid controls, or orders that are not complete
    ///   permutations of the rejected rows.
    /// - `Numerical` when applied cuts do not remove exactly the rows of their proposal masks.
    /// - The callback errors of the rankers and providers, unchanged.
    pub fn run_builtin(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        _rng: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput> {
        validate_input(request.input, self.options)?;
        validate_delegated_orders(request)?;
        let before_passes = self.tracker.work.passes_completed;
        let before_candidates = self.tracker.work.trial_regions + self.tracker.work.final_regions;
        let regions = match native_trim(request, self.options, self.rankings, self.tracker) {
            Ok(result) => result.regions,
            Err(ComponentStrategyError::Callback(error)) => return Err(error),
            Err(ComponentStrategyError::GeometryUnavailable(status)) => {
                self.tracker.note(status);
                request.input.regions.to_vec()
            }
        };
        Ok(ComponentTrimmerOutput {
            candidate_regions: regions,
            work: ComponentExternalWork {
                passes_completed: Some(self.tracker.work.passes_completed - before_passes),
                candidates_evaluated: Some(
                    self.tracker.work.trial_regions + self.tracker.work.final_regions
                        - before_candidates,
                ),
                search_complete: Some(!self.tracker.search_incomplete),
                provider_work: None,
            },
        })
    }
}

/// Custom strategies of one trimming call. The default selects the built-in search and rankings.
#[derive(Default)]
pub struct ComponentTrimmingStrategies<'a> {
    /// Replacement of the complete trimming algorithm. It receives the rankers through its controls.
    pub trimmer: Option<&'a mut dyn ComponentWholeTrimmer>,
    /// Independent cut, component, and complete-pass rankers.
    pub rankings: ComponentRankingStrategies<'a>,
}

impl ComponentTrimmingStrategies<'_> {
    /// Return `true` when a supplied callback replaces a built-in choice.
    pub fn is_configured(&self) -> bool {
        self.trimmer.is_some()
            || self.rankings.cut.is_some()
            || self.rankings.component.is_some()
            || self.rankings.pass.is_some()
    }
}

/// Checked outcome of [`trim_components_with_strategies`].
#[derive(Debug, Clone, Serialize)]
pub struct ComponentStrategyOutcome {
    /// Checked result, or `None` when the initial membership or the first evidence attachment of a region
    /// was unavailable. `work.unavailable` then holds the reason.
    pub trimming: Option<ComponentTrimResult>,
    /// Final component measures, valid only for the returned regions. `None` with `trimming` `None`.
    pub component_measures: Option<Vec<MeasureEstimate>>,
    /// Work of the search and of the callbacks, also when `trimming` is `None`.
    pub work: ComponentStrategyWork,
}

/// Run the component trimming search on finite prepared evidence without evaluating a design model.
///
/// The built-in search first refreshes each region with the supplied rows; the update adds no cut. A
/// refresh that is unavailable, or that changes the observed membership, keeps the region. Measures are
/// read only when a ranker requests them or when the selected output is recorded. Dropped proposals and
/// rejected rank-deficient trials follow the [module documentation](self). A dropped proposal gives the
/// status `GeometryUnavailable`, or `WorkLimit` for a work limit; a rejected rank-deficient trial keeps the
/// search complete. Whole-trimmer output whose containment proof or membership is unavailable keeps the
/// input regions, with `GeometryUnavailable`. Unknown external completion stays explicit and cannot
/// certify convergence. `ordering` supplies custom exclusion orders (see
/// [`trimming_order_with`]); `None` uses `options.order`.
///
/// # Errors
///
/// - `InvalidInput` for a layout from `ComponentLayout::new_partial`, misaligned or nonfinite evidence, NaN
///   scores, region widths that differ from the layout, invalid trim controls, and a protected row that
///   is not initially inside the region product.
/// - The errors of [`trimming_order_with`] for a custom `ordering`.
/// - `InvalidInput` for whole-trimmer output with another region count, changed domains, expanded
///   geometry, a lost protected row, or no viable row left from a set that had one; for missing or
///   over-cap work facts under `maximum_passes`; and for a nonfinite or negative reported duration.
/// - `Numerical` when applied cuts do not remove exactly the rows of their proposal masks.
/// - Every callback error of a ranker, a trimmer, or a provider, unchanged.
pub fn trim_components_with_strategies(
    input: ComponentTrimmingInput<'_>,
    options: &ComponentTrimmingOptions,
    rng: &mut impl RngCore,
    ordering: Option<&mut dyn BoxOrdering>,
    strategies: &mut ComponentTrimmingStrategies<'_>,
) -> Result<ComponentStrategyOutcome> {
    crate::components::require_complete_layout(input.layout)?;
    trim_components_measured(input, options, rng, ordering, strategies, true)
        .map(|(outcome, _)| outcome)
}

/// Run `trim_components_with_strategies`, and measure the selected regions only when `measure_selected` is true.
///
/// With `measure_selected` false, the outcome holds no component measures and the result no `measure`,
/// and no measure request or unavailable measure enters the work, the status, or `geometry_status`.
/// The caller then owns the measure. The proposal box of each region is still computed here, as the
/// measure would compute it, so the stored planar optima that later updates reuse stay the same, and so
/// do all later boxes and draws. The second output is the seconds that built the removal orders.
pub(crate) fn trim_components_measured(
    input: ComponentTrimmingInput<'_>,
    options: &ComponentTrimmingOptions,
    rng: &mut impl RngCore,
    ordering: Option<&mut dyn BoxOrdering>,
    strategies: &mut ComponentTrimmingStrategies<'_>,
    measure_selected: bool,
) -> Result<(ComponentStrategyOutcome, f64)> {
    let native_timings_available = strategies.trimmer.is_none();
    validate_input(input, options)?;
    let order_start = Instant::now();
    let exclude = input.acceptable.mapv(|value| !value);
    let orders = trimming_order_with(exclude.view(), input.scores, options.order, rng, ordering)?;
    let order_seconds = order_start.elapsed().as_secs_f64();
    let mut tracker = Tracker::new(options);
    let mut prepared_regions = Vec::with_capacity(input.regions.len());
    for (component, region) in input.regions.iter().enumerate() {
        let prepared = if region.needs_initial_evidence() {
            let local = input
                .samples
                .select(Axis(1), &input.layout.indices()[component]);
            region.with_evidence(local.view()).map_err(Into::into)
        } else {
            Ok(region.clone())
        };
        match prepared {
            Ok(region) => prepared_regions.push(region),
            Err(ComponentStrategyError::Callback(error)) => return Err(error),
            Err(ComponentStrategyError::GeometryUnavailable(status)) => {
                tracker.note(status);
                let outcome = ComponentStrategyOutcome {
                    trimming: None,
                    component_measures: None,
                    work: tracker.work,
                };
                return Ok((outcome, order_seconds));
            }
        }
    }
    let initial = match memberships(&prepared_regions, input) {
        Ok(value) => value,
        Err(ComponentStrategyError::Callback(error)) => return Err(error),
        Err(ComponentStrategyError::GeometryUnavailable(status)) => {
            tracker.note(status);
            let outcome = ComponentStrategyOutcome {
                trimming: None,
                component_measures: None,
                work: tracker.work,
            };
            return Ok((outcome, order_seconds));
        }
    };
    // A custom whole trimmer receives its regions unchanged, so it owns every update.
    let refreshed = if strategies.trimmer.is_some() {
        prepared_regions
    } else {
        refresh_evidence(&prepared_regions, input, &initial, &mut tracker).map_err(public_error)?
    };
    let input = ComponentTrimmingInput {
        regions: &refreshed,
        ..input
    };
    // Reborrow array views for this synchronous request. The caller's longer data lifetime must
    // not force the locally generated order array to outlive this invocation.
    let scoped_input = ComponentTrimmingInput {
        regions: input.regions,
        layout: input.layout,
        samples: input.samples.view(),
        acceptable: input.acceptable.view(),
        useful: input.useful.view(),
        scores: input.scores.view(),
        protected: input.protected.as_ref().map(|values| values.view()),
    };
    let request = ComponentTrimmerRequest {
        input: scoped_input,
        orders: &orders,
    };
    let initial_inside = product_labels(&initial, input.samples.nrows());
    if let Some(protected) = input.protected
        && (0..protected.len()).any(|i| protected[i] && !initial_inside[i])
    {
        return Err(invalid(
            "protected rows must belong to the initial component product",
        ));
    }
    let had_viable = (0..initial_inside.len())
        .any(|i| initial_inside[i] && input.acceptable[i] && input.useful[i]);
    let mut selected = State::initial(input.regions, &initial);
    let mut external_completion = Some(true);
    if let Some(trimmer) = strategies.trimmer.as_mut() {
        let output = {
            let mut controls = ComponentTrimmingControls {
                options,
                rankings: &mut strategies.rankings,
                tracker: &mut tracker,
            };
            trimmer.trim(&request, &mut controls, rng)?
        };
        validate_external_work(&output.work, options)?;
        external_completion = output.work.search_complete;
        tracker.work.external = Some(output.work);
        let accepted = validate_output(&output.candidate_regions, input, had_viable, &mut tracker)
            .and_then(|inside| {
                // Custom geometry holds no labels of these rows, so it receives its evidence here.
                let regions = output
                    .candidate_regions
                    .iter()
                    .enumerate()
                    .map(|(component, region)| {
                        let local = input
                            .samples
                            .select(Axis(1), &input.layout.indices()[component]);
                        Ok(region.with_evidence(local.view())?)
                    })
                    .collect::<ComponentStrategyResult<Vec<_>>>()?;
                Ok((regions, inside))
            });
        match accepted {
            Ok((regions, inside)) => {
                selected.regions = regions;
                selected.inside = inside;
            }
            Err(ComponentStrategyError::Callback(error)) => return Err(error),
            Err(ComponentStrategyError::GeometryUnavailable(status)) => {
                tracker.note(status);
                tracker.validation_unavailable = true;
            }
        }
    } else {
        selected = native_trim_with_initial(
            &request,
            options,
            &mut strategies.rankings,
            &mut tracker,
            initial,
        )
        .map_err(public_error)?;
    }
    let (component_measures, measure) = if measure_selected {
        let measured = (|| {
            let values = selected
                .regions
                .iter()
                .enumerate()
                .map(|(component, region)| tracker.measure(region, component, false))
                .collect::<ComponentStrategyResult<Vec<_>>>()?;
            let summary = summarize_measures(&values, input, &selected.inside, None)?;
            Ok::<_, ComponentStrategyError>((values, summary.weighted))
        })();
        match measured {
            Ok((values, weighted)) => (Some(values), Some(weighted)),
            Err(ComponentStrategyError::Callback(error)) => return Err(error),
            Err(ComponentStrategyError::GeometryUnavailable(status)) => {
                tracker.note(status);
                (None, None)
            }
        }
    } else {
        // A defined region computes its proposal box at the start of its measure. That box also stores
        // the planar optima that the next update reuses, so it is computed here although no measure runs.
        for region in selected
            .regions
            .iter()
            .filter(|region| region.measure_is_defined())
        {
            region.sampling_box();
        }
        (None, None)
    };
    let counts = Counts::new(input, &selected.inside, &selected.inside, &selected.inside);
    let status = if tracker.proposal_unavailable || tracker.validation_unavailable {
        ComponentTrimStatus::GeometryUnavailable
    } else if tracker.search_incomplete {
        ComponentTrimStatus::WorkLimit
    } else if external_completion != Some(true) {
        ComponentTrimStatus::CompletionUnavailable
    } else {
        ComponentTrimStatus::Complete
    };
    let viable_volume = crate::components::viable_box_volume(
        input.samples,
        &Array1::from_shape_fn(input.samples.nrows(), |row| {
            selected.inside[row] && input.acceptable[row] && input.useful[row]
        }),
    )?;
    // The rows that `counts.residual` counts: inside the selected product and not acceptable.
    let residual_rows: Vec<usize> = (0..input.samples.nrows())
        .filter(|&row| selected.inside[row] && !input.acceptable[row])
        .collect();
    let result = ComponentTrimResult {
        timings: native_timings_available.then(|| tracker.timings.clone()),
        candidate_regions: selected.regions,
        is_inside: selected.inside,
        measure,
        retained_viable: counts.viable,
        viable_volume: Some(viable_volume),
        residual_exclusions: counts.residual,
        residual_exclusion_indices: residual_rows,
        passes_completed: tracker.work.passes_completed,
        candidates_evaluated: tracker.work.trial_regions + tracker.work.final_regions,
        search_complete: status == ComponentTrimStatus::Complete,
        // Only the built-in search observes its passes. A whole trimmer reports them in its external work.
        stopped_at_pass_cap: native_timings_available.then_some(tracker.stopped_at_pass_cap),
        status,
        geometry_status: tracker.work.unavailable.first().copied(),
        unavailable_trials: tracker.unavailable_trials,
        shortcut_trials: tracker.shortcut_trials,
        rank_deficient_trials: tracker.rank_deficient_trials,
        diagnostics: options.retain_diagnostics.then_some(selected.diagnostics),
    };
    let outcome = ComponentStrategyOutcome {
        trimming: Some(result),
        component_measures,
        work: tracker.work,
    };
    Ok((outcome, order_seconds))
}

/// Update each region once with the supplied rows and no cut, so that ranking and output start from the same evidence.
/// Keep a region when its update is unavailable or changes the observed membership.
pub(crate) fn refresh_evidence(
    regions: &[Region],
    input: ComponentTrimmingInput<'_>,
    membership: &[Array1<bool>],
    tracker: &mut Tracker,
) -> ComponentStrategyResult<Vec<Region>> {
    if input.samples.nrows() == 0 {
        return Ok(regions.to_vec());
    }
    let mut refreshed = Vec::with_capacity(regions.len());
    for (component, region) in regions.iter().enumerate() {
        let local = input
            .samples
            .select(Axis(1), &input.layout.indices()[component]);
        let updated = region
            .apply_trimmings(
                local.view(),
                membership[component].view(),
                &[],
                &tracker.options.geometry_work,
            )
            .and_then(|updated| {
                let labels = updated.inside_labels(local.view())?;
                Ok((updated, labels))
            });
        match updated {
            Ok((updated, labels)) if labels == membership[component] => refreshed.push(updated),
            Ok(_) => refreshed.push(region.clone()),
            Err(RegionError::GeometryUnavailable { status, .. }) => {
                tracker.note(status);
                refreshed.push(region.clone());
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(refreshed)
}

/// Count native geometry calls of one trimming call, and hold its controls and step times.
pub(crate) struct Tracker {
    options: ComponentTrimmingOptions,
    work: ComponentStrategyWork,
    timings: TrimmingTimings,
    /// Proposals dropped because their trial geometry was unavailable.
    unavailable_trials: usize,
    /// Trials whose hull membership came from a `fast_trial_membership` shortcut without the full update.
    shortcut_trials: usize,
    /// Rejected hull trials whose inside rows cannot span a full-dimensional hull. They are not unavailable.
    rank_deficient_trials: usize,
    /// A pass cap, a geometry work limit, or a dropped proposal stopped part of the configured search.
    search_incomplete: bool,
    /// The pass cap refused a further requested pass. Unlike `search_incomplete`, no other cause sets it.
    stopped_at_pass_cap: bool,
    /// A proposal was dropped for a reason other than a work limit.
    proposal_unavailable: bool,
    /// Whole-trimmer output could not be validated, so the input regions remain.
    validation_unavailable: bool,
}

impl Tracker {
    /// Start one empty record with the caller's unchanged controls.
    pub(crate) fn new(options: &ComponentTrimmingOptions) -> Self {
        Self {
            options: options.clone(),
            work: ComponentStrategyWork::default(),
            timings: TrimmingTimings::default(),
            unavailable_trials: 0,
            shortcut_trials: 0,
            rank_deficient_trials: 0,
            search_incomplete: false,
            stopped_at_pass_cap: false,
            proposal_unavailable: false,
            validation_unavailable: false,
        }
    }
    /// Retain a distinct unavailable reason in encounter order. A work limit makes the search incomplete.
    fn note(&mut self, status: GeometryStatus) {
        if status == GeometryStatus::WorkLimit {
            self.search_incomplete = true;
        }
        if !self.work.unavailable.contains(&status) {
            self.work.unavailable.push(status);
        }
    }
    /// Record a proposal whose trial failed: reject a rank-deficient trial, or drop an unavailable one.
    ///
    /// `region` is the source region of the trial, and `samples` and `retained` are the rows and labels of its update.
    /// A rank-deficient trial (see `failed_trial_is_rank_deficient`) adds to `rank_deficient_trials`.
    /// It records no unavailable status, so the search stays complete.
    /// Any other unavailable trial adds to `unavailable_trials` and makes the search incomplete. A callback error propagates.
    fn failed_trial(
        &mut self,
        error: ComponentStrategyError,
        region: &Region,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
    ) -> ComponentStrategyResult<()> {
        if let ComponentStrategyError::GeometryUnavailable(status) = error
            && failed_trial_is_rank_deficient(
                status,
                region,
                samples,
                retained,
                &self.options.geometry_work,
            )
        {
            self.rank_deficient_trials += 1;
            return Ok(());
        }
        unavailable_or_error(error, self)?;
        self.unavailable_trials += 1;
        Ok(())
    }
    /// Return box labels, or hull labels from a `fast_trial_membership` shortcut, when the region offers them.
    /// `trials` holds the source region and the rows of the step. `retained` holds the labels of the trial.
    /// The single-fit shortcut fits one region. The guard and the box rule fit none.
    /// A hull shortcut skips fits whose failures are then not recorded, so it adds to `shortcut_trials`.
    fn trial_membership(
        &mut self,
        trials: &PreparedTrimmingTrials<'_>,
        retained: ArrayView1<'_, bool>,
    ) -> ComponentStrategyResult<Option<Array1<bool>>> {
        let Some(trial) =
            trials.trimming_trial_membership(retained, &self.options.geometry_work)?
        else {
            return Ok(None);
        };
        match trial.rule {
            TrialMembershipRule::BoxBounds => {}
            TrialMembershipRule::HullGuard => self.shortcut_trials += 1,
            TrialMembershipRule::HullSingleFit => {
                self.work.trial_regions += 1;
                self.shortcut_trials += 1;
            }
        }
        Ok(Some(trial.is_inside))
    }
    /// Apply supplied cuts to a region and count one construction.
    fn apply(
        &mut self,
        source: &Region,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        cuts: &[RegionCut],
        trial: bool,
    ) -> ComponentStrategyResult<Region> {
        if trial {
            self.work.trial_regions += 1;
        } else {
            self.work.final_regions += 1;
        }
        Ok(source.apply_trimmings_trial(
            samples,
            retained,
            cuts,
            trial,
            &self.options.geometry_work,
        )?)
    }
    /// Apply supplied cuts to the region of `trials` with its rows, and count one construction.
    ///
    /// The result equals `apply` with that region and those rows. A hull trial reuses the prepared label-independent
    /// work of its step (see `PreparedTrimmingTrials`), so the proposals of one target share it.
    fn apply_prepared(
        &mut self,
        trials: &PreparedTrimmingTrials<'_>,
        retained: ArrayView1<'_, bool>,
        cuts: &[RegionCut],
        trial: bool,
    ) -> ComponentStrategyResult<Region> {
        if trial {
            self.work.trial_regions += 1;
        } else {
            self.work.final_regions += 1;
        }
        Ok(trials.apply_trimmings_trial(retained, cuts, trial, &self.options.geometry_work)?)
    }
    /// Return the region's proposals, in their defining order, and record their proposal time.
    fn propose(
        &mut self,
        region: &Region,
        samples: ArrayView2<'_, f64>,
        target: usize,
        keep: ArrayView1<'_, bool>,
    ) -> ComponentStrategyResult<Vec<TrimmingProposal>> {
        let propose_start = Instant::now();
        let result = region.propose_trimming(
            samples,
            target,
            keep,
            &self.options.planar,
            &self.options.corner,
            &self.options.geometry_work,
        );
        self.timings.propose += propose_start.elapsed().as_secs_f64();
        Ok(result?)
    }
    /// Request one finite measure of the region of zero-based component `component`. An unavailable value stays
    /// unavailable. The estimate uses the seed of the component (`component_measure_options`): `seed + component`.
    fn measure(
        &mut self,
        region: &Region,
        component: usize,
        trial: bool,
    ) -> ComponentStrategyResult<MeasureEstimate> {
        self.work.measure_requests += 1;
        self.work.trial_measure_requests += usize::from(trial);
        let value = estimate_measure(
            region,
            &crate::components::component_measure_options(&self.options.measure, component),
            &self.options.geometry_work,
        )?;
        let numeric = value
            .value
            .ok_or_else(|| missing(GeometryStatus::CapabilityUnavailable))?;
        if !numeric.is_finite() || numeric < 0.0 {
            return Err(missing(GeometryStatus::ArithmeticUnavailable));
        }
        Ok(value)
    }
    /// Require the geometry layer's whole-set nominal containment proof. Never infer it from sampled labels.
    fn subset(&mut self, proposed: &Region, source: &Region) -> ComponentStrategyResult<bool> {
        self.work.containment_queries += 1;
        if let Some(dynamic) = proposed.as_dynamic() {
            let evidence = dynamic.geometry_subset_evidence(source, &self.options.geometry_work)?;
            self.work.provider_operations.push(evidence.work);
            return evidence.is_subset.ok_or_else(|| {
                missing(
                    evidence
                        .status
                        .unwrap_or(GeometryStatus::CapabilityUnavailable),
                )
            });
        }
        Ok(geometry_is_subset(
            proposed,
            source,
            &self.options.geometry_work,
        )?)
    }
}

/// One complete pass: its regions, its actual row membership, and its accepted cuts.
///
/// A region with exact proposal masks stays at its starting geometry during the search, and its accepted cuts wait in `cuts`.
/// Other regions change at each accepted cut.
#[derive(Clone)]
struct State {
    regions: Vec<Region>,
    inside: Array1<bool>,
    component_inside: Vec<Array1<bool>>,
    diagnostics: Vec<ComponentCutRecord>,
    cuts: Vec<ComponentPassCut>,
}

impl State {
    /// Start a pass from the frozen regions and their initial memberships.
    fn initial(regions: &[Region], component_inside: &[Array1<bool>]) -> Self {
        let rows = component_inside.first().map_or(0, Array1::len);
        Self {
            regions: regions.to_vec(),
            inside: product_labels(component_inside, rows),
            component_inside: component_inside.to_vec(),
            diagnostics: Vec::new(),
            cuts: Vec::new(),
        }
    }

    /// Return the accepted cut descriptions of one component, in application order.
    fn component_cuts(&self, component: usize) -> Vec<RegionCut> {
        self.cuts
            .iter()
            .filter(|cut| cut.component == component)
            .map(|cut| cut.cut.clone())
            .collect()
    }
}

/// Replay state of an unanchored pass before a step. Unchanged parts are shared.
///
/// Cuts and diagnostics only grow during a pass, so a prefix stores their counts. The lists of the
/// complete unanchored pass then give the prefix lists.
struct PassPrefix {
    regions: Vec<Rc<Region>>,
    cut_count: usize,
    diagnostic_count: usize,
    component_inside: Vec<Rc<Array1<bool>>>,
}

/// Before its first departure, protecting an anchor cannot change the built-in decisions.
/// An anchored pass therefore resumes from the recorded state.
///
/// A row leaves the product at most once, so the product membership before step `s` is the initial
/// membership of the rows whose `exit_step` is at least `s`. The prefixes therefore store no product mask.
struct PassReplay {
    exit_step: Vec<usize>,
    states: Vec<(usize, PassPrefix)>,
    /// Accepted cuts of the complete unanchored pass, in application order.
    cuts: Vec<ComponentPassCut>,
    /// Retained cut records of the complete unanchored pass, in application order.
    diagnostics: Vec<ComponentCutRecord>,
    /// Product membership and default pass rank of the complete unanchored pass.
    /// An anchor that this pass keeps to the end gives an identical anchored pass.
    final_pass: Option<(Array1<bool>, Vec<f64>)>,
}

/// Exact proposal inputs inside one trimming call: the component, the target, the membership, and the keep labels.
/// An exact-mask region does not change during the search, so equal inputs give equal proposals.
/// The membership and the keep labels are packed with one bit per row (`packed_flags`), so equal keys mean equal labels.
#[derive(PartialEq, Eq, Hash)]
struct ProposalKey {
    component: usize,
    target: usize,
    members: Vec<u64>,
    keep: Vec<u64>,
}

/// Pack Boolean labels into 64-bit words, row `i` in bit `i % 64` of word `i / 64`.
/// Labels of equal length are equal exactly when their packed words are equal.
fn packed_flags(flags: &Array1<bool>) -> Vec<u64> {
    let mut words = vec![0u64; flags.len().div_ceil(64)];
    for (i, &flag) in flags.iter().enumerate() {
        words[i / 64] |= u64::from(flag) << (i % 64);
    }
    words
}

/// Pure sample counts. They do not request geometric measures.
#[derive(Clone, Default)]
struct Counts {
    viable: usize,
    residual: usize,
    removed: usize,
    nonexcluded: usize,
    local_viable: usize,
    local_removed: usize,
    local_nonexcluded: usize,
}

impl Counts {
    /// Count global and component-local populations from aligned authoritative sample labels.
    ///
    /// `inside` is the product membership, `local` the component membership, and `local_before` the component
    /// membership before the cut. Viable means acceptable and useful. Residual rows are inside and not acceptable.
    /// Removed rows are outside and not acceptable. Nonexcluded rows are inside and acceptable.
    /// The local counts apply the same rules to the component membership. One pass over the rows fills every count.
    fn new(
        input: ComponentTrimmingInput<'_>,
        inside: &Array1<bool>,
        local: &Array1<bool>,
        local_before: &Array1<bool>,
    ) -> Self {
        let mut counts = Self::default();
        for i in 0..input.samples.nrows() {
            let acceptable = input.acceptable[i];
            let viable = acceptable && input.useful[i];
            counts.viable += usize::from(inside[i] && viable);
            counts.residual += usize::from(inside[i] && !acceptable);
            counts.removed += usize::from(!inside[i] && !acceptable);
            counts.nonexcluded += usize::from(inside[i] && acceptable);
            counts.local_viable += usize::from(local[i] && viable);
            counts.local_removed += usize::from(local_before[i] && !local[i] && !acceptable);
            counts.local_nonexcluded += usize::from(local[i] && acceptable);
        }
        counts
    }
    /// Return the default finite lexicographic cut ranking.
    fn cut_rank(&self) -> Vec<f64> {
        vec![
            self.viable as f64,
            -(self.residual as f64),
            self.local_removed as f64,
            self.local_viable as f64,
            self.local_nonexcluded as f64,
        ]
    }
    /// Return the default finite lexicographic complete-pass ranking.
    fn pass_rank(&self) -> Vec<f64> {
        vec![
            self.viable as f64,
            -(self.residual as f64),
            self.nonexcluded as f64,
        ]
    }
}

/// Counts of the current pass state for one exact-mask component, before any of its proposals.
///
/// An exact proposal mask removes member rows from the component, and a removed row leaves the product when it was inside.
/// `Counts::new` on the masks of a proposal therefore equals these counts after subtracting the removed rows:
/// a removed row leaves the component counts, and also the product counts when it was inside the product.
/// This needs one pass over the proposal mask instead of three row masks and one counting pass over all rows.
/// The search uses it only to skip proposals that cannot become the selected one. The selected proposal still builds its masks.
struct MaskCounts {
    /// `Counts::new` of the current product and component memberships.
    base: Counts,
    /// Whether the current product keeps every protected row.
    protected_kept: bool,
}

impl MaskCounts {
    /// Count the current product membership `inside` and the component membership `members`.
    fn new(
        input: ComponentTrimmingInput<'_>,
        inside: &Array1<bool>,
        members: &Array1<bool>,
    ) -> Self {
        Self {
            base: Counts::new(input, inside, members, members),
            protected_kept: keeps_protected(input, inside),
        }
    }

    /// Return whether the proposal keeps the anchor, and its counts, or `None` when it loses a protected row.
    ///
    /// `indices` maps the local mask positions to full rows, and `removal` is the exact proposal mask.
    /// The results equal `keeps_anchor`, `Counts::new`, and `keeps_protected` of the full proposal masks.
    fn after_removal(
        &self,
        input: ComponentTrimmingInput<'_>,
        inside: &Array1<bool>,
        indices: &[usize],
        removal: &Array1<bool>,
        anchor: Option<usize>,
    ) -> Option<(bool, Counts)> {
        if !self.protected_kept {
            return None;
        }
        let mut counts = self.base.clone();
        let mut keeps_anchor = true;
        for (&row, _) in indices.iter().zip(removal).filter(|(_, removed)| **removed) {
            // The current product keeps every protected row, so a removed protected row leaves the product.
            if input.protected.is_some_and(|protected| protected[row]) {
                return None;
            }
            keeps_anchor &= anchor != Some(row);
            let acceptable = input.acceptable[row];
            let viable = usize::from(acceptable && input.useful[row]);
            let (accepted, rejected) = (usize::from(acceptable), usize::from(!acceptable));
            counts.local_viable -= viable;
            counts.local_nonexcluded -= accepted;
            counts.local_removed += rejected;
            if inside[row] {
                counts.viable -= viable;
                counts.residual -= rejected;
                counts.nonexcluded -= accepted;
                counts.removed += rejected;
            }
        }
        Some((keeps_anchor, counts))
    }
}

/// Return whether a usable proposal replaces the selected one of its component.
/// A proposal that keeps the anchor wins over one that does not. Otherwise the larger rank wins, and an exact tie keeps the earlier proposal.
fn replaces_selected(
    keeps_anchor: bool,
    rank: &[f64],
    selected: Option<&(Vec<f64>, Candidate)>,
) -> bool {
    selected.is_none_or(|(old, previous)| {
        (keeps_anchor & !previous.keeps_anchor)
            || (keeps_anchor == previous.keeps_anchor && rank > old.as_slice())
    })
}

/// How one usable proposal obtained its membership. This decides how the selected cut is applied.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MembershipSource {
    /// The proposal mask gives it exactly. The cut waits for the selected pass, and a mismatch is an error.
    ExactMask,
    /// A dynamic provider declares exact masks. The cut applies at selection, and a mismatch is an error.
    ProviderMask,
    /// `trimming_trial_membership` gives it. The cut applies at selection, and a mismatch is an error.
    Helper,
    /// A trial region gives it. The final update replaces the trial, and its membership is authoritative.
    Trial,
}

/// One usable proposal and its per-trial-only lazy caches.
struct Candidate {
    keeps_anchor: bool,
    component: usize,
    target: usize,
    anchor: Option<usize>,
    cut: RegionCut,
    /// Labels of the rows that the proposal keeps, for a box or hull refit.
    retained: Array1<bool>,
    inside: Array1<bool>,
    component_inside: Array1<bool>,
    source: MembershipSource,
    counts: Counts,
    trial: Option<ComponentStrategyResult<Region>>,
    measures: Option<ComponentStrategyResult<ComponentStrategyMeasures>>,
}

/// The data that one component trial needs: its current region and the cuts that wait for the selected pass.
struct TrialContext<'a> {
    state: &'a State,
    samples: ArrayView2<'a, f64>,
    /// Full rows of the current component members, in member order.
    indices: &'a [usize],
    /// Local coordinates of the member rows, aligned with `indices`.
    /// `None` when a stored proposal list made them unnecessary: such a component has exact masks and builds no trial membership.
    members: Option<ArrayView2<'a, f64>>,
    /// Pass geometry and peer measures that the proposals of this target share, or `None` to measure each proposal on its own.
    shared: Option<&'a RefCell<SharedPassMeasures>>,
    /// The current region of the component and `samples`, with the label-independent trial work of this step.
    /// Every proposal of the target updates this region with these rows, so its hull trials share that work.
    trials: &'a PreparedTrimmingTrials<'a>,
}

/// The pass geometry of one target step and the measures of its components, shared by the proposals of that step.
///
/// The built-in `ViableThenMeasure` ranking measures each proposal as the product of its trial and the pass
/// geometry of the other components. Within one target step the pass state does not change, and a native
/// measure uses a fixed local seed, so the pass geometry and each peer measure are the same for every proposal.
/// The step therefore builds the pass geometry once and measures each component once, at its first request.
/// An unavailable result is kept too, so every later proposal receives it. A provider or a custom ranker
/// can observe each call, so those searches do not share these values.
struct SharedPassMeasures {
    /// Pass geometry of the step: `pass_regions` of the current state.
    regions: Option<ComponentStrategyResult<Vec<Region>>>,
    /// Measure of each pass region, in component order.
    measures: Vec<Option<ComponentStrategyResult<MeasureEstimate>>>,
}

impl Candidate {
    /// Build trial=true once from the starting region, the accepted cuts, and this cut. Keep the result with this proposal.
    /// Return a borrow of the kept trial region, or a copy of its kept error.
    fn trial(
        &mut self,
        context: &TrialContext<'_>,
        tracker: &mut Tracker,
    ) -> ComponentStrategyResult<&Region> {
        if self.trial.is_none() {
            let mut cuts = if self.source == MembershipSource::ExactMask {
                context.state.component_cuts(self.component)
            } else {
                Vec::new()
            };
            cuts.push(self.cut.clone());
            // `context.trials` holds `context.state.regions[self.component]` and `context.samples`.
            self.trial =
                Some(tracker.apply_prepared(context.trials, self.retained.view(), &cuts, true));
        }
        match self.trial.as_ref().expect("trial cache initialized") {
            Ok(region) => Ok(region),
            Err(error) => Err(error.clone()),
        }
    }
    /// Compute both measures once, building this trial only if its geometry is needed.
    fn measured(
        &mut self,
        context: &TrialContext<'_>,
        input: ComponentTrimmingInput<'_>,
        tracker: &mut Tracker,
    ) -> ComponentStrategyResult<ComponentStrategyMeasures> {
        if self.measures.is_none() && context.shared.is_some() {
            let result = self.measured_with_shared(context, input, tracker);
            self.measures = Some(result);
        }
        if self.measures.is_none() {
            let result = (|| {
                let trial = self.trial(context, tracker)?.clone();
                let mut product = pass_regions(context.state, input, tracker)?;
                product[self.component] = trial;
                measure_product(
                    &product,
                    input,
                    &self.inside,
                    Some(self.component),
                    true,
                    tracker,
                )
            })();
            self.measures = Some(result);
        }
        self.measures
            .as_ref()
            .expect("measure cache initialized")
            .clone()
    }

    /// Measure this trial with the shared pass geometry and peer measures of its target step.
    ///
    /// The steps and their order are those of the unshared measure: build the trial, build the pass geometry,
    /// then measure the components in order and stop at the first unavailable measure. The trial takes the
    /// place of its own component. The values are therefore equal; only the repeated constructions and
    /// measure requests of the peers are gone.
    fn measured_with_shared(
        &mut self,
        context: &TrialContext<'_>,
        input: ComponentTrimmingInput<'_>,
        tracker: &mut Tracker,
    ) -> ComponentStrategyResult<ComponentStrategyMeasures> {
        let component = self.component;
        let mut shared = context
            .shared
            .expect("shared pass measures requested")
            .borrow_mut();
        let trial = self.trial(context, tracker)?;
        let SharedPassMeasures { regions, measures } = &mut *shared;
        let regions = regions
            .get_or_insert_with(|| pass_regions(context.state, input, tracker))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut values = Vec::with_capacity(regions.len());
        for (index, region) in regions.iter().enumerate() {
            let value = if index == component {
                tracker.measure(trial, component, true)
            } else {
                measures[index]
                    .get_or_insert_with(|| tracker.measure(region, index, true))
                    .clone()
            };
            values.push(value?);
        }
        summarize_measures(&values, input, &self.inside, Some(component))
    }
}

/// Return the geometry of a pass, with the waiting planar and corner cuts as trial updates.
/// Only a measure or a custom pass ranker needs this geometry. The default search does not build it.
fn pass_regions(
    state: &State,
    input: ComponentTrimmingInput<'_>,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<Vec<Region>> {
    let mut regions = state.regions.clone();
    for (component, region) in regions.iter_mut().enumerate() {
        let cuts = state.component_cuts(component);
        if region.has_exact_proposal_masks() && !cuts.is_empty() {
            let local = input
                .samples
                .select(Axis(1), &input.layout.indices()[component]);
            *region = tracker.apply(
                region,
                local.view(),
                state.component_inside[component].view(),
                &cuts,
                true,
            )?;
        }
    }
    Ok(regions)
}

/// Run the greedy search from checked orders, including fresh initial membership observations.
fn native_trim(
    request: &ComponentTrimmerRequest<'_>,
    options: &ComponentTrimmingOptions,
    rankers: &mut ComponentRankingStrategies<'_>,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<State> {
    let initial = memberships(request.input.regions, request.input)?;
    let refreshed = refresh_evidence(request.input.regions, request.input, &initial, tracker)?;
    let refreshed_request = ComponentTrimmerRequest {
        input: ComponentTrimmingInput {
            regions: &refreshed,
            ..request.input
        },
        orders: request.orders,
    };
    native_trim_with_initial(&refreshed_request, options, rankers, tracker, initial)
}

/// Examine configured order/anchor passes, and return the selected pass with its final geometry.
///
/// Each pass visits the targets of one order. Each component offers its best usable proposal, and one component performs the removal.
/// Planar and corner regions rank from their masks. Their accepted cuts of the selected pass apply once, with `trial=false`.
/// Applied membership must equal the mask membership, otherwise this returns a numerical error, because the proposal would not hold what it claims.
/// A proposal that removes the last viable row stays usable: the pass ranking decides, and the workflow reports `no-valid-sample`.
/// The search stays greedy. It is not a global geometric optimum.
fn native_trim_with_initial(
    request: &ComponentTrimmerRequest<'_>,
    options: &ComponentTrimmingOptions,
    rankers: &mut ComponentRankingStrategies<'_>,
    tracker: &mut Tracker,
    initial: Vec<Array1<bool>>,
) -> ComponentStrategyResult<State> {
    let input = request.input;
    let rows = input.samples.nrows();
    let initial_inside = product_labels(&initial, rows);
    let viable = Array1::from_shape_fn(rows, |i| input.acceptable[i] && input.useful[i]);
    let mut best = State::initial(input.regions, &initial);
    let local_points: Vec<Array2<f64>> = input
        .layout
        .indices()
        .iter()
        .map(|indices| input.samples.select(Axis(1), indices))
        .collect();
    // Custom rankers need every observable call. Only the default selectors keep their choice on a subset.
    let replay_enabled = options.ranking == ComponentCutRanking::SampleCounts
        && rankers.cut.is_none()
        && rankers.component.is_none()
        && rankers.pass.is_none()
        && input
            .regions
            .iter()
            .all(|region| !matches!(region, Region::Dynamic(_)))
        && options.passes != TrimmingPasses::Single;
    // The built-in measure ranking shares the pass geometry and the peer measures of one target step
    // (`SharedPassMeasures`). A provider or a custom ranker can observe every call, so it keeps them separate.
    let share_pass_measures = options.ranking == ComponentCutRanking::ViableThenMeasure
        && rankers.cut.is_none()
        && rankers.component.is_none()
        && rankers.pass.is_none()
        && input
            .regions
            .iter()
            .all(|region| !matches!(region, Region::Dynamic(_)));
    // Exact-mask proposals are stored only where an anchored pass can reuse them.
    // Single passes store no proposals: each order meets a target once, and two orders reach an equal
    // membership and keep state only by coincidence, because each order removes other rows first.
    // Only the unanchored pass of each order inserts entries, so the store holds at most one entry per
    // order, target, and component. Anchored passes and later orders look them up. An anchored pass
    // leaves the unanchored path where it protects its anchor, so its own entries were not reused.
    // The store shares each list, so a lookup copies no proposal.
    let use_proposal_cache = options.passes != TrimmingPasses::Single;
    let mut replays: Vec<Option<PassReplay>> = (0..request.orders.len()).map(|_| None).collect();
    let mut proposal_cache: HashMap<ProposalKey, Rc<[TrimmingProposal]>> = HashMap::new();
    let anchors: Vec<Option<usize>> = std::iter::once(None)
        .chain(
            (0..rows)
                .filter(|&i| {
                    options.passes != TrimmingPasses::Single && initial_inside[i] && viable[i]
                })
                .map(Some),
        )
        .collect();
    let mut best_rank: Option<Vec<f64>> = None;
    let mut seen = vec![false; rows];
    'passes: for anchor in anchors {
        if request.orders.is_empty() {
            break;
        }
        if options.passes == TrimmingPasses::Reduced && anchor.is_some_and(|i| seen[i]) {
            continue;
        }
        let mut anchor_best: Option<(Vec<f64>, Array1<bool>)> = None;
        for (order_index, order) in request.orders.iter().enumerate() {
            if options
                .maximum_passes
                .is_some_and(|cap| tracker.work.passes_completed >= cap)
            {
                // The cap refuses this requested pass, so the search ends at the pass cap.
                tracker.search_incomplete = true;
                tracker.stopped_at_pass_cap = true;
                break 'passes;
            }
            let replay = anchor.filter(|_| replay_enabled).map(|anchor| {
                let replay = replays[order_index]
                    .as_ref()
                    .expect("unanchored pass ran first");
                (anchor, replay)
            });
            // An anchor that the unanchored pass keeps to the end gives the same cuts, membership, and rank.
            // That pass counts as completed. Its equal rank cannot replace the earlier unanchored pass as the best pass.
            if let Some((anchor, replay)) = replay
                && replay.exit_step[anchor] == order.len()
            {
                let (inside, rank) = replay.final_pass.as_ref().expect("unanchored pass ended");
                tracker.work.passes_completed += 1;
                if anchor_best.as_ref().is_none_or(|(old, _)| rank > old) {
                    anchor_best = Some((rank.clone(), inside.clone()));
                }
                continue;
            }
            let mut first_step = 0usize;
            let mut state = if let Some((anchor, replay)) = replay {
                first_step = replay.exit_step[anchor];
                let (prefix_step, prefix) = replay
                    .states
                    .iter()
                    .rev()
                    .find(|(step, _)| *step <= first_step)
                    .expect("initial prefix is retained");
                let mut state = State {
                    regions: prefix
                        .regions
                        .iter()
                        .map(|region| region.as_ref().clone())
                        .collect(),
                    inside: Array1::from_shape_fn(rows, |row| {
                        initial_inside[row] && replay.exit_step[row] >= *prefix_step
                    }),
                    component_inside: prefix
                        .component_inside
                        .iter()
                        .map(|mask| mask.as_ref().clone())
                        .collect(),
                    diagnostics: replay.diagnostics[..prefix.diagnostic_count].to_vec(),
                    cuts: replay.cuts[..prefix.cut_count].to_vec(),
                };
                for cut in &mut state.cuts {
                    cut.anchor = Some(anchor);
                }
                for diagnostic in &mut state.diagnostics {
                    diagnostic.anchor = Some(anchor);
                }
                state
            } else {
                State::initial(input.regions, &initial)
            };
            let record_replay = replay_enabled && anchor.is_none();
            let mut shared_regions: Vec<Rc<Region>> = if record_replay {
                state.regions.iter().cloned().map(Rc::new).collect()
            } else {
                Vec::new()
            };
            let mut shared_members: Vec<Rc<Array1<bool>>> = if record_replay {
                state
                    .component_inside
                    .iter()
                    .cloned()
                    .map(Rc::new)
                    .collect()
            } else {
                Vec::new()
            };
            if record_replay {
                replays[order_index] = Some(PassReplay {
                    exit_step: vec![order.len(); rows],
                    states: vec![(
                        0,
                        PassPrefix {
                            regions: shared_regions.clone(),
                            cut_count: 0,
                            diagnostic_count: 0,
                            component_inside: shared_members.clone(),
                        },
                    )],
                    cuts: Vec::new(),
                    diagnostics: Vec::new(),
                    final_pass: None,
                });
            }
            for (step, &target) in order.iter().enumerate().skip(first_step) {
                if !state.inside[target] {
                    continue;
                }
                let rank_start = Instant::now();
                let previous_propose = tracker.timings.propose;
                let previous_apply = tracker.timings.apply;
                let keep_full = Array1::from_shape_fn(rows, |row| state.inside[row] && viable[row]);
                let keep_bits = use_proposal_cache.then(|| packed_flags(&keep_full));
                // The pass state changes only when this step accepts a cut, after every proposal is ranked.
                let shared = share_pass_measures.then(|| {
                    RefCell::new(SharedPassMeasures {
                        regions: None,
                        measures: vec![None; local_points.len()],
                    })
                });
                let mut choices: Vec<(Vec<f64>, Candidate)> = Vec::new();
                for (component, local) in local_points.iter().enumerate() {
                    let component_members = &state.component_inside[component];
                    let indices: Vec<usize> = (0..rows).filter(|&i| component_members[i]).collect();
                    let Some(target_local) = indices.iter().position(|&i| i == target) else {
                        continue;
                    };
                    let deferred = state.regions[component].has_exact_proposal_masks();
                    let key = keep_bits
                        .as_ref()
                        .filter(|_| deferred)
                        .map(|keep| ProposalKey {
                            component,
                            target,
                            members: packed_flags(component_members),
                            keep: keep.clone(),
                        });
                    let cached = key
                        .as_ref()
                        .and_then(|key| proposal_cache.get(key))
                        .map(Rc::clone);
                    let reused = cached.is_some();
                    // A stored list needs no member rows: the region of a stored list has exact masks.
                    let members = (!reused).then(|| local.select(Axis(0), &indices));
                    let proposed = if let Some(proposals) = cached {
                        Ok(proposals)
                    } else {
                        let keep = keep_full.select(Axis(0), &indices);
                        let proposed = tracker
                            .propose(
                                &state.regions[component],
                                members.as_ref().expect("member rows selected").view(),
                                target_local,
                                keep.view(),
                            )
                            .map(Rc::<[TrimmingProposal]>::from);
                        if let (Some(key), Ok(proposals), None) = (key, &proposed, anchor) {
                            proposal_cache.insert(key, Rc::clone(proposals));
                        }
                        proposed
                    };
                    let proposals = match proposed {
                        Ok(value) => value,
                        Err(error) => {
                            unavailable_or_error(error, tracker)?;
                            continue;
                        }
                    };
                    if !reused {
                        tracker.work.proposals_generated += proposals.len();
                    }
                    // The region and the rows stay fixed for every proposal of this target.
                    let trials = state.regions[component].prepare_trimming_trials(local.view());
                    let context = TrialContext {
                        state: &state,
                        samples: local.view(),
                        indices: &indices,
                        members: members.as_ref().map(|rows| rows.view()),
                        shared: shared.as_ref(),
                        trials: &trials,
                    };
                    let mut selected: Option<(Vec<f64>, Candidate)> = None;
                    // A box or hull trial refits the retained labels. It checks only the type and width of a planar cut.
                    // Two proposals with equal retained labels therefore give the same trial, membership, and built-in rank.
                    // An exact tie keeps the earlier proposal, so a repeated mask cannot be selected, and the search skips it.
                    // The skip comes before the trial, so a repeated mask adds to no trial count: shortcut, unavailable, or rank-deficient.
                    // A custom cut ranker receives the cut itself, so it still ranks every proposal.
                    // A removal mask covers exactly the member rows, so equal removal masks give equal retained labels.
                    // A hash set of the masks finds a repeat without comparing it with every earlier mask.
                    let skips_repeated_masks = rankers.cut.is_none()
                        && matches!(
                            state.regions[component],
                            Region::BoundingBox(_) | Region::ConvexHull(_)
                        );
                    let mut tried_masks: HashSet<&Array1<bool>> = HashSet::new();
                    // With exact masks and the default count ranking, the counts of a proposal decide whether it can be selected.
                    let mask_counts = (deferred
                        && rankers.cut.is_none()
                        && options.ranking == ComponentCutRanking::SampleCounts)
                        .then(|| MaskCounts::new(input, &state.inside, component_members));
                    // With several workers, the hull trials of this target run first on scoped threads.
                    // The loop below takes each result at its proposal, so it counts and ranks in proposal order.
                    let mut computed = parallel_hull_trials(
                        options,
                        skips_repeated_masks,
                        &trials,
                        &proposals,
                        target_local,
                        component_members,
                        &indices,
                        members.as_ref().map(|rows| rows.view()),
                    );
                    for (proposal_index, proposal) in proposals.iter().enumerate() {
                        tracker.work.proposals_considered += 1;
                        if proposal.removal.len() != indices.len() {
                            return Err(invalid(
                                "proposal mask does not align with current component members",
                            )
                            .into());
                        }
                        if !proposal.removal[target_local] {
                            continue;
                        }
                        if skips_repeated_masks && !tried_masks.insert(&proposal.removal) {
                            continue;
                        }
                        // Skip a proposal that loses a protected row or cannot replace the selected proposal.
                        // The remaining proposals take the full path below, which gives them the same decision.
                        if let Some(mask_counts) = &mask_counts {
                            let Some((keeps_anchor, counts)) = mask_counts.after_removal(
                                input,
                                &state.inside,
                                &indices,
                                &proposal.removal,
                                anchor,
                            ) else {
                                continue;
                            };
                            if !replaces_selected(
                                keeps_anchor,
                                &counts.cut_rank(),
                                selected.as_ref(),
                            ) {
                                continue;
                            }
                        }
                        let mut retained = component_members.clone();
                        for (j, &i) in indices.iter().enumerate() {
                            retained[i] &= !proposal.removal[j];
                        }
                        let mut candidate = match usable_candidate(
                            proposal.cut.clone(),
                            &retained,
                            component,
                            target,
                            anchor,
                            component_members,
                            &context,
                            input,
                            tracker,
                            computed
                                .as_mut()
                                .and_then(|trials| trials[proposal_index].take()),
                        ) {
                            Ok(value) => value,
                            Err(error) => {
                                tracker.failed_trial(
                                    error,
                                    &state.regions[component],
                                    local.view(),
                                    retained.view(),
                                )?;
                                continue;
                            }
                        };
                        if candidate.inside[target] || !keeps_protected(input, &candidate.inside) {
                            continue;
                        }
                        let rank = match rank_cut(
                            &mut candidate,
                            &context,
                            input,
                            &mut rankers.cut,
                            options,
                            tracker,
                        ) {
                            Ok(value) => value,
                            Err(error) => {
                                tracker.failed_trial(
                                    error,
                                    &state.regions[component],
                                    local.view(),
                                    retained.view(),
                                )?;
                                continue;
                            }
                        };
                        if replaces_selected(candidate.keeps_anchor, &rank, selected.as_ref()) {
                            selected = Some((rank, candidate));
                        }
                    }
                    if let Some((_, mut candidate)) = selected {
                        match rank_cut(
                            &mut candidate,
                            &context,
                            input,
                            &mut rankers.component,
                            options,
                            tracker,
                        ) {
                            Ok(rank) => choices.push((rank, candidate)),
                            Err(error) => unavailable_or_error(error, tracker)?,
                        }
                    }
                }
                while !choices.is_empty() {
                    let mut index = 0;
                    for i in 1..choices.len() {
                        if (choices[i].1.keeps_anchor & !choices[index].1.keeps_anchor)
                            || (choices[i].1.keeps_anchor == choices[index].1.keeps_anchor
                                && choices[i].0 > choices[index].0)
                        {
                            index = i;
                        }
                    }
                    let (_, candidate) = choices.remove(index);
                    let component = candidate.component;
                    let apply_start = Instant::now();
                    let accepted = accept_candidate(
                        &candidate,
                        anchor,
                        &state,
                        local_points[component].view(),
                        input,
                        tracker,
                    );
                    tracker.timings.apply += apply_start.elapsed().as_secs_f64();
                    let (region, local, product) = match accepted {
                        Ok(Some(value)) => value,
                        Ok(None) => continue,
                        Err(error) => {
                            unavailable_or_error(error, tracker)?;
                            tracker.unavailable_trials += 1;
                            continue;
                        }
                    };
                    if record_replay {
                        let replay = replays[order_index].as_mut().expect("recording prefix");
                        for row in 0..rows {
                            if state.inside[row] && !product[row] {
                                replay.exit_step[row] = step;
                            }
                        }
                    }
                    let region_changed = region.is_some();
                    if let Some(region) = region {
                        state.regions[component] = region;
                    }
                    state.component_inside[component] = local;
                    state.inside = product;
                    state.cuts.push(ComponentPassCut {
                        component,
                        target,
                        anchor,
                        cut: candidate.cut.clone(),
                    });
                    if options.retain_diagnostics {
                        let counts = Counts::new(
                            input,
                            &state.inside,
                            &state.component_inside[component],
                            &state.component_inside[component],
                        );
                        let measured = pass_regions(&state, input, tracker).and_then(|regions| {
                            measure_product(
                                &regions,
                                input,
                                &state.inside,
                                Some(component),
                                false,
                                tracker,
                            )
                        });
                        let (measure, status) = match measured {
                            Ok(value) => (Some(value.weighted), None),
                            Err(ComponentStrategyError::Callback(error)) => {
                                return Err(error.into());
                            }
                            Err(ComponentStrategyError::GeometryUnavailable(status)) => {
                                (None, Some(status))
                            }
                        };
                        state.diagnostics.push(ComponentCutRecord {
                            component,
                            target,
                            anchor,
                            retained_viable: counts.viable,
                            residual_exclusions: counts.residual,
                            viable_volume: Some(crate::components::viable_box_volume(
                                input.samples,
                                &Array1::from_shape_fn(rows, |row| {
                                    state.inside[row] && input.acceptable[row] && input.useful[row]
                                }),
                            )?),
                            weighted_measure: measure,
                            measure_status: status,
                        });
                    }
                    if record_replay {
                        // An exact-mask region waits for the selected pass, so its shared region stays valid.
                        if region_changed {
                            shared_regions[component] = Rc::new(state.regions[component].clone());
                        }
                        shared_members[component] =
                            Rc::new(state.component_inside[component].clone());
                        replays[order_index]
                            .as_mut()
                            .expect("recording prefix")
                            .states
                            .push((
                                step + 1,
                                PassPrefix {
                                    regions: shared_regions.clone(),
                                    cut_count: state.cuts.len(),
                                    diagnostic_count: state.diagnostics.len(),
                                    component_inside: shared_members.clone(),
                                },
                            ));
                    }
                    break;
                }
                tracker.timings.rank += (rank_start.elapsed().as_secs_f64()
                    - (tracker.timings.propose - previous_propose)
                    - (tracker.timings.apply - previous_apply))
                    .max(0.0);
            }
            tracker.work.passes_completed += 1;
            let counts = Counts::new(input, &state.inside, &state.inside, &state.inside);
            let rank = if let Some(ranker) = rankers.pass.as_mut() {
                tracker.work.ranking_calls += 1;
                let pass = tracker.work.passes_completed - 1;
                let regions = match pass_regions(&state, input, tracker) {
                    Ok(value) => value,
                    Err(error) => {
                        unavailable_or_error(error, tracker)?;
                        continue;
                    }
                };
                let mut cached = None;
                let mut load = || {
                    cached
                        .get_or_insert_with(|| {
                            measure_product(&regions, input, &state.inside, None, true, tracker)
                        })
                        .clone()
                };
                let mut diagnostic = ComponentPassDiagnostic {
                    pass,
                    anchor,
                    viable_inside: counts.viable,
                    excluded_inside: counts.residual,
                    nonexcluded_inside: counts.nonexcluded,
                    is_inside: state.inside.view(),
                    regions: &regions,
                    cuts: &state.cuts,
                    viable_samples: input.samples,
                    viable_rows: Array1::from_shape_fn(rows, |row| {
                        state.inside[row] && input.acceptable[row] && input.useful[row]
                    }),
                    viable_volume_cache: None,
                    load: &mut load,
                };
                let ranked = ranker(&mut diagnostic).and_then(validate_rank);
                let ranked = ranked.and_then(|rank| match &cached {
                    Some(Err(ComponentStrategyError::GeometryUnavailable(status))) => {
                        Err(missing(*status))
                    }
                    _ => Ok(rank),
                });
                match ranked {
                    Ok(value) => value,
                    Err(error) => {
                        unavailable_or_error(error, tracker)?;
                        continue;
                    }
                }
            } else {
                counts.pass_rank()
            };
            if record_replay {
                let replay = replays[order_index].as_mut().expect("recording prefix");
                replay.cuts = state.cuts.clone();
                replay.diagnostics = state.diagnostics.clone();
                replay.final_pass = Some((state.inside.clone(), rank.clone()));
            }
            if best_rank.as_ref().is_none_or(|old| rank > *old) {
                best_rank = Some(rank.clone());
                best = state.clone();
            }
            if anchor_best.as_ref().is_none_or(|(old, _)| rank > *old) {
                anchor_best = Some((rank, state.inside));
            }
        }
        if let Some((_, inside)) = anchor_best {
            for i in 0..rows {
                seen[i] |= inside[i] && viable[i];
            }
        }
        if let Some(i) = anchor {
            seen[i] = true;
        }
        if options.passes == TrimmingPasses::Reduced
            && (0..rows).all(|i| !initial_inside[i] || !viable[i] || seen[i])
        {
            break;
        }
    }
    let apply_start = Instant::now();
    apply_waiting_cuts(&mut best, &initial, &local_points, tracker)?;
    tracker.timings.apply += apply_start.elapsed().as_secs_f64();
    Ok(best)
}

/// Apply the accepted planar and corner cuts of the selected pass in one update, with `trial=false`.
///
/// One trim therefore adds one to the redundancy counter of a region, and the detailed proof runs at the cadence boundary.
/// The applied membership must equal the mask membership. A difference returns an error, because the proposal would not hold what it claims.
/// An unavailable update states no membership, so it cannot disagree with a mask. That region stays
/// valid and unchanged, its rows return to its initial membership, and the search is incomplete.
fn apply_waiting_cuts(
    best: &mut State,
    initial: &[Array1<bool>],
    local_points: &[Array2<f64>],
    tracker: &mut Tracker,
) -> ComponentStrategyResult<()> {
    for (component, local) in local_points.iter().enumerate() {
        let cuts = best.component_cuts(component);
        if cuts.is_empty() || !best.regions[component].has_exact_proposal_masks() {
            continue;
        }
        let local = local.view();
        let region = tracker.apply(
            &best.regions[component],
            local,
            best.component_inside[component].view(),
            &cuts,
            false,
        );
        let region = match region {
            Ok(value) => value,
            Err(ComponentStrategyError::GeometryUnavailable(status)) => {
                tracker.note(status);
                tracker.search_incomplete = true;
                best.component_inside[component] = initial[component].clone();
                best.inside = product_labels(&best.component_inside, best.inside.len());
                continue;
            }
            Err(error) => return Err(error),
        };
        let labels = region.inside_labels(local)?;
        let applied = &initial[component] & &labels;
        if applied != best.component_inside[component] {
            return Err(invalid_mask().into());
        }
        best.regions[component] = region;
    }
    Ok(())
}

/// Return the error for selected cuts that do not remove exactly the rows of their proposal masks.
fn invalid_mask() -> DesignOptError {
    DesignOptError::Numerical("applied cuts must remove exactly the rows of their masks".into())
}

/// Find the membership of one proposal, from its mask, from a helper, or from a trial region.
///
/// `computed` holds the trial of this proposal when a worker thread already ran it (see `parallel_hull_trials`).
/// It then takes the place of the trial and its member labels, with the same count and the same errors.
#[allow(
    clippy::too_many_arguments,
    reason = "The cut, its labels, its position in the search, and the search context are independent."
)]
fn usable_candidate(
    cut: RegionCut,
    retained: &Array1<bool>,
    component: usize,
    target: usize,
    anchor: Option<usize>,
    component_members: &Array1<bool>,
    context: &TrialContext<'_>,
    input: ComponentTrimmingInput<'_>,
    tracker: &mut Tracker,
    computed: Option<ComputedHullTrial>,
) -> ComponentStrategyResult<Candidate> {
    let rows = input.samples.nrows();
    let region = &context.state.regions[component];
    let provider_masks = region
        .as_dynamic()
        .is_some_and(|value| value.capabilities().exact_proposal_masks);
    let mut candidate = Candidate {
        keeps_anchor: false,
        component,
        target,
        anchor,
        cut,
        component_inside: retained.clone(),
        inside: Array1::from_elem(rows, false),
        retained: retained.clone(),
        source: if region.has_exact_proposal_masks() {
            MembershipSource::ExactMask
        } else if provider_masks {
            MembershipSource::ProviderMask
        } else {
            MembershipSource::Trial
        },
        // The counts need the membership of the proposal. They are set below, once it is known.
        counts: Counts::default(),
        trial: None,
        measures: None,
    };
    if candidate.source == MembershipSource::Trial {
        let labels = if let Some(labels) =
            tracker.trial_membership(context.trials, candidate.retained.view())?
        {
            candidate.source = MembershipSource::Helper;
            Array1::from_shape_fn(rows, |i| component_members[i] && labels[i])
        } else if let Some(computed) = computed {
            // A worker thread ran this trial. It counts as the one trial construction of `Candidate::trial`.
            tracker.work.trial_regions += 1;
            let (hull, labels) = computed?;
            candidate.trial = Some(Ok(Region::ConvexHull(hull)));
            labels?
        } else {
            let selected_members = context.members.map(|members| (context.indices, members));
            let trial = candidate.trial(context, tracker)?;
            member_labels(trial, context.samples, component_members, selected_members)?
        };
        candidate.component_inside = labels;
    }
    candidate.inside = Array1::from_shape_fn(rows, |i| {
        context.state.inside[i] && candidate.component_inside[i]
    });
    candidate.counts = Counts::new(
        input,
        &candidate.inside,
        &candidate.component_inside,
        component_members,
    );
    candidate.keeps_anchor =
        anchor.is_none_or(|row| !component_members[row] || candidate.component_inside[row]);
    Ok(candidate)
}

/// A hull trial that a worker thread ran: the refit hull and the membership of every row in it, or the refit error.
/// A member-label error stays inside, because the serial step reports it only after a successful refit.
type ComputedHullTrial = RegionResult<(ConvexHullRegion, RegionResult<Array1<bool>>)>;

/// Run the hull trials of one target on scoped threads, before the serial proposal loop takes them.
///
/// The output is `None` when the serial loop runs the trials itself, else one entry per proposal. An entry
/// holds the trial of each proposal that the loop tries: it removes the target, and its mask occurs for the
/// first time (`skips_repeated_masks` is true without a custom cut ranker).
///
/// The trials run only for a fitted or pending hull without `fast_trial_membership`, with more than one
/// worker, and with at least two trials. Step 1 (serial) selects the proposals that the serial loop tries.
/// It stops at the first misaligned mask, where the serial loop returns its error. Step 2 (parallel) refits
/// the hull and classifies the member rows for each selected proposal. Step 3 is the serial loop: it counts,
/// ranks, and selects in proposal order, so every count, status, and decision is the same as without threads.
/// The trials of one target refit the same prepared hull with the same rows, and only the retained labels
/// differ, so they are independent. A trial whose candidate the serial loop rejects early, or that follows a
/// callback error, still runs; its result is dropped, and it adds no count.
#[allow(
    clippy::too_many_arguments,
    reason = "The step, its proposals, and its member rows are independent inputs of one trial batch."
)]
fn parallel_hull_trials(
    options: &ComponentTrimmingOptions,
    skips_repeated_masks: bool,
    trials: &PreparedTrimmingTrials<'_>,
    proposals: &[TrimmingProposal],
    target_local: usize,
    members: &Array1<bool>,
    indices: &[usize],
    member_rows: Option<ArrayView2<'_, f64>>,
) -> Option<Vec<Option<ComputedHullTrial>>> {
    if options.workers.is_serial() || !skips_repeated_masks {
        return None;
    }
    let Region::ConvexHull(hull) = trials.region() else {
        return None;
    };
    if hull.options().fast_trial_membership {
        return None;
    }
    let shared = trials.shared_hull_trials()?;
    let member_rows = member_rows?;
    // Step 1: the proposals that the serial loop tries, with their retained labels and their planar cuts.
    // A `RegionCut` can hold a provider description that must stay on this thread, so the workers receive
    // the planar cut itself. A hull proposal has a planar cut; any other cut leaves the trials to the serial loop.
    let mut seen: HashSet<&Array1<bool>> = HashSet::new();
    let mut selected: Vec<(usize, Array1<bool>, PlanarCut)> = Vec::new();
    for (index, proposal) in proposals.iter().enumerate() {
        if proposal.removal.len() != indices.len() {
            break;
        }
        if !proposal.removal[target_local] || !seen.insert(&proposal.removal) {
            continue;
        }
        let RegionCut::Planar(cut) = &proposal.cut else {
            return None;
        };
        let mut retained = members.clone();
        for (j, &i) in indices.iter().enumerate() {
            retained[i] &= !proposal.removal[j];
        }
        selected.push((index, retained, cut.clone()));
    }
    if selected.len() < 2 {
        return None;
    }
    // Step 2: each trial reads only the shared prepared hull, its own labels and cut, and the member rows.
    let outcomes = map_ordered(options.workers, &selected, |_, (_, retained, cut)| {
        hull_trial(
            shared,
            retained,
            cut,
            indices,
            member_rows,
            members.len(),
            &options.geometry_work,
        )
    });
    let mut computed: Vec<Option<ComputedHullTrial>> = (0..proposals.len()).map(|_| None).collect();
    for ((index, _, _), outcome) in selected.iter().zip(outcomes) {
        computed[*index] = Some(outcome);
    }
    Some(computed)
}

/// Refit the hull of one trial and classify the member rows in it, as `Candidate::trial` and `member_labels` do.
///
/// The output is the refit hull and one label per row, or the refit error. A row outside the members stays outside.
fn hull_trial(
    trials: SharedHullTrials<'_, '_>,
    retained: &Array1<bool>,
    cut: &PlanarCut,
    indices: &[usize],
    member_rows: ArrayView2<'_, f64>,
    rows: usize,
    policy: &GeometryWorkPolicy,
) -> ComputedHullTrial {
    let cuts = [RegionCut::Planar(cut.clone())];
    let hull = trials.apply_trimmings_trial(retained.view(), &cuts, policy)?;
    let labels = hull.inside_labels(member_rows).map(|labels| {
        let mut inside = Array1::from_elem(rows, false);
        for (&row, &label) in indices.iter().zip(&labels) {
            inside[row] = label;
        }
        inside
    });
    Ok((hull, labels))
}

/// Return the membership of an updated component region among the current component members, one label per row.
///
/// The caller can pass the member row indices with their local coordinates when it has already selected them.
/// A row outside the current members stays outside, because the product keeps only member rows.
/// A native hull labels each row by itself, so it classifies only the member rows and leaves the other labels false.
/// Other regions classify every row: a provider can observe the rows of each call, and a box classifies cheaply.
fn member_labels(
    region: &Region,
    samples: ArrayView2<'_, f64>,
    members: &Array1<bool>,
    selected: Option<(&[usize], ArrayView2<'_, f64>)>,
) -> ComponentStrategyResult<Array1<bool>> {
    let rows = samples.nrows();
    if !matches!(region, Region::ConvexHull(_)) {
        let labels = region.inside_labels(samples)?;
        return Ok(Array1::from_shape_fn(rows, |i| members[i] && labels[i]));
    }
    let (owned_indices, owned_rows);
    let (indices, member_rows) = if let Some(selected) = selected {
        selected
    } else {
        owned_indices = (0..rows).filter(|&i| members[i]).collect::<Vec<_>>();
        owned_rows = samples.select(Axis(0), &owned_indices);
        (owned_indices.as_slice(), owned_rows.view())
    };
    let labels = region.inside_labels(member_rows)?;
    let mut inside = Array1::from_elem(rows, false);
    for (&row, &label) in indices.iter().zip(&labels) {
        inside[row] = label;
    }
    Ok(inside)
}

/// Apply a selected cut, unless it waits for the selected pass. Return its region, component membership, and product membership.
/// `None` means that the applied geometry no longer removes the target, so the next component offers its cut.
#[allow(
    clippy::type_complexity,
    reason = "The tuple is the accepted state of one cut, and only one caller reads it."
)]
fn accept_candidate(
    candidate: &Candidate,
    anchor: Option<usize>,
    state: &State,
    local: ArrayView2<'_, f64>,
    input: ComponentTrimmingInput<'_>,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<Option<(Option<Region>, Array1<bool>, Array1<bool>)>> {
    if candidate.source == MembershipSource::ExactMask {
        return Ok(Some((
            None,
            candidate.component_inside.clone(),
            candidate.inside.clone(),
        )));
    }
    let component = candidate.component;
    let rows = input.samples.nrows();
    let members = &state.component_inside[component];
    let (region, applied) =
        if let (MembershipSource::Trial, Region::ConvexHull(_), Some(Ok(trial))) = (
            candidate.source,
            &state.regions[component],
            &candidate.trial,
        ) {
            // A hull update ignores the trial flag: the trial and the final update are the same refit of the
            // same region, rows, retained labels, and cut. The kept trial is therefore the final region, and
            // the candidate already holds its membership. No second refit runs, so no final construction is counted.
            (trial.clone(), candidate.component_inside.clone())
        } else {
            let region = tracker.apply(
                &state.regions[component],
                local,
                candidate.retained.view(),
                std::slice::from_ref(&candidate.cut),
                false,
            );
            // An unavailable update states no membership, so the caller records the incomplete search.
            let region = region?;
            let applied = member_labels(&region, local, members, None)?;
            if candidate.source != MembershipSource::Trial && applied != candidate.component_inside
            {
                return Err(invalid_mask().into());
            }
            (region, applied)
        };
    let product = Array1::from_shape_fn(rows, |i| state.inside[i] && applied[i]);
    let required_anchor = anchor.filter(|&row| candidate.keeps_anchor && members[row]);
    if product[candidate.target]
        || required_anchor.is_some_and(|row| !product[row])
        || !keeps_protected(input, &product)
    {
        return Ok(None);
    }
    Ok(Some((Some(region), applied, product)))
}

/// Rank one proposal using a lazy diagnostic. Callback errors keep their original shared error.
fn rank_cut(
    candidate: &mut Candidate,
    context: &TrialContext<'_>,
    input: ComponentTrimmingInput<'_>,
    ranker: &mut Option<&mut ComponentCutRanker<'_>>,
    options: &ComponentTrimmingOptions,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<Vec<f64>> {
    if let Some(ranker) = ranker.as_mut() {
        tracker.work.ranking_calls += 1;
        let counts = candidate.counts.clone();
        let cut = candidate.cut.clone();
        let (component, target, anchor) = (candidate.component, candidate.target, candidate.anchor);
        let viable_rows = Array1::from_shape_fn(input.samples.nrows(), |row| {
            candidate.inside[row] && input.acceptable[row] && input.useful[row]
        });
        let mut load = || candidate.measured(context, input, tracker);
        let mut diagnostic = ComponentCutDiagnostic {
            component,
            target,
            anchor,
            cut: &cut,
            viable_inside: counts.viable,
            excluded_inside: counts.residual,
            excluded_removed: counts.removed,
            nonexcluded_inside: counts.nonexcluded,
            component_viable_inside: counts.local_viable,
            component_excluded_removed: counts.local_removed,
            component_nonexcluded_inside: counts.local_nonexcluded,
            viable_samples: input.samples,
            viable_rows,
            viable_volume_cache: None,
            load: &mut load,
        };
        let ranked = ranker(&mut diagnostic).and_then(validate_rank);
        ranked.and_then(|rank| match &candidate.measures {
            Some(Err(ComponentStrategyError::GeometryUnavailable(status))) => Err(missing(*status)),
            _ => Ok(rank),
        })
    } else if options.ranking == ComponentCutRanking::ViableThenMeasure {
        let value = candidate.measured(context, input, tracker)?;
        Ok(vec![
            candidate.counts.viable as f64,
            value.weighted,
            -(candidate.counts.residual as f64),
        ])
    } else {
        Ok(candidate.counts.cut_rank())
    }
}

/// Reject empty or nonfinite rank vectors before comparing any alternatives.
fn validate_rank(rank: Vec<f64>) -> ComponentStrategyResult<Vec<f64>> {
    if rank.is_empty() || rank.iter().any(|value| !value.is_finite()) {
        return Err(invalid("component strategy ranking must be nonempty and finite").into());
    }
    Ok(rank)
}

/// Check supplied data before callbacks or geometry work. Empty sample sets remain valid finite evidence.
fn validate_input(
    input: ComponentTrimmingInput<'_>,
    options: &ComponentTrimmingOptions,
) -> Result<()> {
    let n = input.samples.nrows();
    if input.regions.len() != input.layout.n_components()
        || input.samples.ncols() != input.layout.dimension()
        || input.samples.iter().any(|value| !value.is_finite())
        || input.acceptable.len() != n
        || input.useful.len() != n
        || input.scores.len() != n
        || input.scores.iter().any(|value| value.is_nan())
        || input.protected.is_some_and(|value| value.len() != n)
        || options.maximum_passes == Some(0)
        || options.measure.number_samples == Some(0)
        || options.measure.evaluation_batch_size == Some(0)
    {
        return Err(invalid(
            "component strategy inputs must align, with finite designs and valid trim controls",
        ));
    }
    for (region, indices) in input.regions.iter().zip(input.layout.indices()) {
        if region.bounds().dimension() != indices.len() {
            return Err(invalid(
                "component strategy region widths must match the layout",
            ));
        }
    }
    options
        .planar
        .validate()
        .map_err(|error| public_error(error.into()))?;
    options
        .corner
        .validate()
        .map_err(|error| public_error(error.into()))?;
    Ok(())
}

/// Validate each delegated order as a complete permutation of rejected full-design rows, without geometry queries.
fn validate_delegated_orders(request: &ComponentTrimmerRequest<'_>) -> Result<()> {
    let rows = request.input.samples.nrows();
    let rejected = request
        .input
        .acceptable
        .iter()
        .filter(|&&value| !value)
        .count();
    for order in request.orders {
        if order.len() != rejected {
            return Err(invalid(
                "delegated component orders must contain every rejected row exactly once",
            ));
        }
        let mut seen = vec![false; rows];
        for &index in order {
            if index >= rows || request.input.acceptable[index] || seen[index] {
                return Err(invalid(
                    "delegated component orders must be complete in-range rejected-row permutations",
                ));
            }
            seen[index] = true;
        }
    }
    Ok(())
}

/// Require reported passes and completion under a configured pass cap. Missing facts stay unknown otherwise.
fn validate_external_work(
    work: &ComponentExternalWork,
    options: &ComponentTrimmingOptions,
) -> Result<()> {
    if options
        .maximum_passes
        .is_some_and(|cap| work.passes_completed.is_none_or(|value| value > cap))
        || (options.maximum_passes.is_some() && work.search_complete.is_none())
    {
        return Err(invalid(
            "whole component trimmer must report work and completion within configured caps",
        ));
    }
    if let Some(value) = &work.provider_work
        && value
            .elapsed_seconds
            .is_some_and(|seconds| !seconds.is_finite() || seconds < 0.0)
    {
        return Err(invalid(
            "whole trimmer duration must be finite and nonnegative",
        ));
    }
    Ok(())
}

/// Prove domains and whole-set containment, then recompute protected/viable labels without model calls.
fn validate_output(
    regions: &[Region],
    input: ComponentTrimmingInput<'_>,
    had_viable: bool,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<Array1<bool>> {
    if regions.len() != input.regions.len() {
        return Err(invalid("whole component trimmer must return one region per component").into());
    }
    for (proposed, prior) in regions.iter().zip(input.regions) {
        if proposed.bounds() != prior.bounds() {
            return Err(
                invalid("whole component trimmer must preserve each declared domain").into(),
            );
        }
        if !tracker.subset(proposed, prior)? {
            return Err(invalid("whole component trimmer expanded its input geometry").into());
        }
    }
    let inside = product_labels(&memberships(regions, input)?, input.samples.nrows());
    if input
        .protected
        .is_some_and(|protected| (0..inside.len()).any(|i| protected[i] && !inside[i]))
    {
        return Err(invalid("whole component trimmer removed protected evidence").into());
    }
    if had_viable && !(0..inside.len()).any(|i| inside[i] && input.acceptable[i] && input.useful[i])
    {
        return Err(invalid("whole component trimmer removed every viable row").into());
    }
    Ok(inside)
}

/// Classify every local block.
fn memberships(
    regions: &[Region],
    input: ComponentTrimmingInput<'_>,
) -> ComponentStrategyResult<Vec<Array1<bool>>> {
    regions
        .iter()
        .zip(input.layout.indices())
        .map(|(region, indices)| {
            let local = input.samples.select(Axis(1), indices);
            Ok(region.inside_labels(local.view())?)
        })
        .collect()
}

/// Intersect aligned component labels without further geometric work.
fn product_labels(local: &[Array1<bool>], rows: usize) -> Array1<bool> {
    Array1::from_shape_fn(rows, |i| local.iter().all(|values| values[i]))
}

/// Keep every explicit protected row inside. No other evidence rule rejects a cut.
fn keeps_protected(input: ComponentTrimmingInput<'_>, inside: &Array1<bool>) -> bool {
    input
        .protected
        .is_none_or(|protected| (0..inside.len()).all(|i| !protected[i] || inside[i]))
}

/// Measure one concrete region product. Positive overflow/underflow remains unavailable arithmetic.
fn measure_product(
    regions: &[Region],
    input: ComponentTrimmingInput<'_>,
    inside: &Array1<bool>,
    component: Option<usize>,
    trial: bool,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<ComponentStrategyMeasures> {
    // The product holds every component in component order, so the position is the component index.
    let mut values = Vec::with_capacity(regions.len());
    for (index, region) in regions.iter().enumerate() {
        values.push(tracker.measure(region, index, trial)?);
    }
    summarize_measures(&values, input, inside, component)
}

/// Aggregate already observed finite component measures without spending new geometry work.
fn summarize_measures(
    values: &[MeasureEstimate],
    input: ComponentTrimmingInput<'_>,
    inside: &Array1<bool>,
    component: Option<usize>,
) -> ComponentStrategyResult<ComponentStrategyMeasures> {
    let total = crate::components::product_measure(values)?;
    let count = inside.iter().filter(|&&value| value).count();
    let useful = (0..inside.len())
        .filter(|&i| inside[i] && input.useful[i])
        .count();
    let fraction = if count == 0 {
        0.0
    } else {
        useful as f64 / count as f64
    };
    let weighted = total * fraction;
    if total > 0.0 && fraction > 0.0 && weighted == 0.0 {
        return Err(missing(GeometryStatus::ArithmeticUnavailable));
    }
    Ok(ComponentStrategyMeasures {
        component: if let Some(index) = component {
            values[index]
                .value
                .ok_or_else(|| missing(GeometryStatus::CapabilityUnavailable))?
        } else {
            total
        },
        total,
        weighted,
    })
}

/// Return whether a failed proposal trial is rank-deficient, so the search rejects it instead of dropping it.
///
/// `status` is the unavailable status of the failed trial. `region` is the trial's source region, and `samples`
/// and `retained` are the rows and labels of the trial update. True requires a `Degenerate` status and a hull
/// update whose inside rows cannot span a full-dimensional hull (`Region::trimming_trial_is_rank_deficient`).
/// The rank test of a hull fit gives `Degenerate`, so other statuses skip the query. A failed query returns false.
/// False keeps the failure on the unavailable path, which makes the search incomplete.
/// When the kept rows pass the rank test, the query repeats the preliminary fit to find the merged rows.
/// The construction counts do not include that repeated fit. The failed trial itself stays counted as an attempt.
/// The reason for the rejection is in the [module documentation](self).
pub(crate) fn failed_trial_is_rank_deficient(
    status: GeometryStatus,
    region: &Region,
    samples: ArrayView2<'_, f64>,
    retained: ArrayView1<'_, bool>,
    policy: &designopt_regions::GeometryWorkPolicy,
) -> bool {
    status == GeometryStatus::Degenerate
        && matches!(
            region.trimming_trial_is_rank_deficient(samples, retained, policy),
            Ok(true)
        )
}

/// Record geometry that the search had to skip and continue; propagate a caller failure unchanged.
/// A skipped step makes the search incomplete, so it cannot certify convergence.
fn unavailable_or_error(
    error: ComponentStrategyError,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<()> {
    match error {
        ComponentStrategyError::GeometryUnavailable(status) => {
            tracker.note(status);
            tracker.search_incomplete = true;
            tracker.proposal_unavailable |= status != GeometryStatus::WorkLimit;
            Ok(())
        }
        other => Err(other),
    }
}

/// Construct a shared configuration error with its original text.
fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}
/// Construct a typed ordinary geometric stop.
fn missing(status: GeometryStatus) -> ComponentStrategyError {
    ComponentStrategyError::GeometryUnavailable(status)
}
/// Preserve original callback errors at the public boundary; standalone unavailable errors retain their status text.
fn public_error(error: ComponentStrategyError) -> DesignOptError {
    match error {
        ComponentStrategyError::Callback(error) => error,
        ComponentStrategyError::GeometryUnavailable(status) => DesignOptError::Numerical(format!(
            "component strategy geometry unavailable: {status:?}"
        )),
    }
}
