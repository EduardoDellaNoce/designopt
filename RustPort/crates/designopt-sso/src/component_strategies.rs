//! Mutable component trimming strategies with checked geometry and lazy measures.
//!
//! Rankings compare finite vectors lexicographically. Larger values win; exact ties keep the
//! earlier proposal, component, or pass. A measure belongs to one concrete trial only.
//! Whole-trimmer callbacks do not supply authoritative membership or containment evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::components::{
    ComponentCutRanking, ComponentCutRecord, ComponentLayout, ComponentTrimResult,
    ComponentTrimStatus, ComponentTrimmingOptions, ProposalCache, ProposalCacheKey,
};
use crate::models::TrimmingTimings;
use crate::{BoxOrdering, TrimmingPasses, trimming_order_with};
use designopt_core::{DesignOptError, Result};
use designopt_regions::{
    CandidateRegion, DynamicWorkEvidence, GeometryStatus, MeasureEstimate, Region, RegionCut,
    RegionError, estimate_measure, geometry_is_subset,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::RngCore;
use serde::Serialize;
use std::{rc::Rc, time::Instant};

/// A callback failure or an explicitly unavailable geometric observation.
#[derive(Debug, Clone)]
pub enum ComponentStrategyError {
    /// Preserve the original shared error, including its variant and message.
    Callback(DesignOptError),
    /// Omit this geometric candidate. This cannot certify search completion.
    GeometryUnavailable(GeometryStatus),
}

/// A strategy result. Lazy geometric unavailability is separate from callback failure.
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

/// Additional operation-wide native query limits. None leaves a limit disabled.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ComponentStrategyLimits {
    /// Cap explicit native region operations, including mandatory output validation.
    pub maximum_geometry_queries: Option<usize>,
    /// Cap membership-tested sample rows and reported measure rows across components and trials.
    pub maximum_membership_evaluations: Option<usize>,
}

/// Caller-reported whole-trimmer facts. None is unavailable, never zero work.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ComponentExternalWork {
    /// Reported complete order/anchor passes. Required when a pass cap applies.
    pub passes_completed: Option<usize>,
    /// Reported region constructions. Required when a candidate cap applies.
    pub candidates_evaluated: Option<usize>,
    /// Whether the caller completed its configured search, if known.
    pub search_complete: Option<bool>,
    /// Additional opaque work. A missing record does not assert zero internal work.
    pub provider_work: Option<DynamicWorkEvidence>,
}

/// One coordinator operation that can submit rows to membership classification.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum ComponentMembershipOperation {
    /// Explicit classification of prepared rows.
    Classification,
    /// Native proposal-mask classification, admitted before direction masks are evaluated.
    ProposalMasks,
    /// Exact concrete-box trial membership, without constructing evidence or scored classification.
    TrialMembership,
    /// Evidence attachment, including hull vertices.
    EvidenceAttachment,
    /// Native cut application, including stored-definition refreshes.
    CutApplication,
    /// Generic sampled measurement; exact measurement can release this reservation.
    Measure,
}

/// Admitted internal work and its optional observed completion, for one operation.
/// A failed wrapper can hide whether its internal classification started. None retains that uncertainty.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentMembershipAdmission {
    /// Coordinator operation that owns this admission.
    pub operation: ComponentMembershipOperation,
    /// Maximum known native rows admitted before entering the operation.
    pub rows_admitted: usize,
    /// Maximum known internal classification calls admitted with those rows.
    pub classification_calls_admitted: usize,
    /// Successfully returned membership rows, or unknown internal completion after failure.
    pub completed_rows: Option<usize>,
    /// Successfully returned classification calls, or unknown internal completion after failure.
    pub completed_classification_calls: Option<usize>,
}

/// Observed native work and separate opaque evidence for one invocation.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ComponentStrategyWork {
    /// Complete native order/anchor passes.
    pub passes_completed: usize,
    /// Proposal descriptions actually returned by region operations.
    pub proposals_generated: usize,
    /// Proposal descriptions actually examined.
    pub proposals_considered: usize,
    /// Actual trial=true region construction attempts.
    pub trial_regions: usize,
    /// Actual trial=false region construction attempts.
    pub final_regions: usize,
    /// Explicit native region operation calls, including failed calls.
    pub geometry_queries: usize,
    /// Direct classification calls entered, plus internal calls confirmed by a successful wrapper.
    pub classification_calls: usize,
    /// Successfully returned membership rows plus reported measure rows.
    pub membership_evaluations: usize,
    /// Admitted rows whose internal completion is unknown. They still consume the row budget.
    pub membership_rows_reserved: usize,
    /// Known classification admissions and optional completion. Rejected admissions add no record.
    pub membership_admissions: Vec<ComponentMembershipAdmission>,
    /// Actual measure requests. Repeated reads of one diagnostic do not add requests.
    pub measure_requests: usize,
    /// Measure requests made while ranking trials. Final output measures are separate.
    pub trial_measure_requests: usize,
    /// Whole-set containment proof requests.
    pub containment_queries: usize,
    /// Calls to supplied cut, component, or pass rankers.
    pub ranking_calls: usize,
    /// Internal callback work is unobserved. These counters cover coordinator operations only.
    pub callback_internal_work: Option<DynamicWorkEvidence>,
    /// One optional work observation per opaque operation. Unreported internal work remains None.
    pub provider_operations: Vec<Option<DynamicWorkEvidence>>,
    /// Whole-trimmer reported work. None means the built-in search ran directly.
    pub external: Option<ComponentExternalWork>,
    /// Distinct missing geometry reasons in encounter order.
    pub unavailable: Vec<GeometryStatus>,
}

/// Exact prepared full-design evidence. Viable labels guide ranking; protected rows must survive.
#[derive(Clone, Copy)]
pub struct ComponentTrimmingInput<'a> {
    /// Frozen source regions in component order.
    pub regions: &'a [Region],
    /// Complete disjoint coordinate layout.
    pub layout: &'a ComponentLayout,
    /// Finite sample-major full designs.
    pub samples: ArrayView2<'a, f64>,
    /// Authoritative acceptability labels, one per sample.
    pub acceptable: ArrayView1<'a, bool>,
    /// Authoritative usefulness labels, one per sample.
    pub useful: ArrayView1<'a, bool>,
    /// Exclusion-order scores. Positive infinity is allowed; NaN and negative infinity are not.
    pub scores: ArrayView1<'a, f64>,
    /// Extra protected rows, or no extra protection. Every true row must initially belong to the product.
    pub protected: Option<ArrayView1<'a, bool>>,
}

/// Concrete nonnegative component and product measures from one lazy observation.
#[derive(Debug, Clone, Copy)]
pub struct ComponentStrategyMeasures {
    /// Measure of the proposed component, or the product for a complete-pass diagnostic.
    pub component: f64,
    /// Full unweighted product measure.
    pub total: f64,
    /// Product measure multiplied by sampled useful fraction.
    pub weighted: f64,
}

/// Count evidence for a cut. Reading either measure requests and caches the same trial calculation.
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
    /// Estimate retained viable volume from full-design sample rows, once per diagnostic.
    /// Return the viable bounding-box volume times its sampled viable fraction; no geometry call is made.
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

    /// Return this trial's finite nonnegative component measure; calculate it on first access only.
    pub fn component_measure(&mut self) -> ComponentStrategyResult<f64> {
        Ok((self.load)()?.component)
    }
    /// Return this trial's finite nonnegative product measure; reuse the first measure observation.
    pub fn total_measure(&mut self) -> ComponentStrategyResult<f64> {
        Ok((self.load)()?.total)
    }
    /// Return this trial's usefulness-weighted product measure; reuse the first observation.
    pub fn weighted_measure(&mut self) -> ComponentStrategyResult<f64> {
        Ok((self.load)()?.weighted)
    }
}

/// An accepted geometric cut in one complete pass. It requires no diagnostic measure.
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

/// Complete-pass sample evidence. Pass measures are also lazy and local to this concrete pass.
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
    /// Actual candidate geometry in component order. Inspection does not request a measure.
    pub regions: &'a [Region],
    /// Accepted cuts for this candidate pass, in application order.
    pub cuts: &'a [ComponentPassCut],
    viable_samples: ArrayView2<'a, f64>,
    viable_rows: Array1<bool>,
    viable_volume_cache: Option<Result<f64>>,
    load: &'a mut dyn FnMut() -> ComponentStrategyResult<ComponentStrategyMeasures>,
}

impl ComponentPassDiagnostic<'_> {
    /// Estimate retained viable volume from full-design sample rows, once per diagnostic.
    /// Return the viable bounding-box volume times its sampled viable fraction; no geometry call is made.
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

    /// Return the finite nonnegative measure of this pass's concrete region product, once per pass.
    pub fn total_measure(&mut self) -> ComponentStrategyResult<f64> {
        Ok((self.load)()?.total)
    }
}

/// Rank one proposal. Larger nonempty finite vectors win lexicographically.
pub type ComponentCutRanker<'a> =
    dyn FnMut(&mut ComponentCutDiagnostic<'_>) -> ComponentStrategyResult<Vec<f64>> + 'a;
/// Rank one complete pass. Exact ties preserve the earlier pass.
pub type ComponentPassRanker<'a> =
    dyn FnMut(&mut ComponentPassDiagnostic<'_>) -> ComponentStrategyResult<Vec<f64>> + 'a;

/// Independent mutable rankings. Missing callbacks preserve the selected built-in policy.
#[derive(Default)]
pub struct ComponentRankingStrategies<'a> {
    /// Rank proposals within each component.
    pub cut: Option<&'a mut ComponentCutRanker<'a>>,
    /// Rank each component's best available proposal.
    pub component: Option<&'a mut ComponentCutRanker<'a>>,
    /// Rank complete order/anchor passes.
    pub pass: Option<&'a mut ComponentPassRanker<'a>>,
}

/// Whole-trimmer request. Orders and numerical controls are checked before callback invocation.
pub struct ComponentTrimmerRequest<'a> {
    /// Immutable source evidence. Callbacks cannot replace authoritative labels.
    pub input: ComponentTrimmingInput<'a>,
    /// Complete local exclusion orders, translated to full-design row indices.
    pub orders: &'a [Vec<usize>],
}

/// Geometry returned by a whole trimmer. Membership and count claims are never accepted from it.
pub struct ComponentTrimmerOutput {
    /// One candidate per component with unchanged declared domains.
    pub candidate_regions: Vec<Region>,
    /// Optional reported work and completion. Mandatory native validation remains independent.
    pub work: ComponentExternalWork,
}

/// Invoke a mutable whole-trimming algorithm without a Send or Sync requirement.
pub trait ComponentWholeTrimmer {
    /// Return candidate geometry from prepared evidence, checked controls, and the explicit generator.
    /// Native postvalidation proves containment and classifies samples without calling a model.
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
    /// Invoke the caller closure with the same checked request and controls.
    fn trim(
        &mut self,
        request: &ComponentTrimmerRequest<'_>,
        controls: &mut ComponentTrimmingControls<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<ComponentTrimmerOutput> {
        self(request, controls, rng)
    }
}

/// Whole-trimmer controls share immutable original caps and rankers with the built-in algorithm.
/// Read configuration through the accessors. Replacing the original configuration is not permitted.
///
/// ```compile_fail
/// use designopt_sso::component_strategies::ComponentTrimmingControls;
/// use designopt_sso::components::ComponentTrimmingOptions;
/// fn replace_options(controls: &mut ComponentTrimmingControls<'_, '_>,
///                    replacement: &'static ComponentTrimmingOptions) {
///     controls.options = replacement;
/// }
/// ```
///
/// ```compile_fail
/// use designopt_sso::component_strategies::{ComponentStrategyLimits, ComponentTrimmingControls};
/// fn replace_limits(controls: &mut ComponentTrimmingControls<'_, '_>,
///                   replacement: &'static ComponentStrategyLimits) {
///     controls.limits = replacement;
/// }
/// ```
pub struct ComponentTrimmingControls<'a, 'b> {
    /// Original native trim settings, including pass, construction, measure, and geometry caps.
    options: &'a ComponentTrimmingOptions,
    /// Operation-wide native query caps, including mandatory postvalidation.
    limits: &'a ComponentStrategyLimits,
    rankings: &'a mut ComponentRankingStrategies<'b>,
    tracker: &'a mut Tracker,
}

impl ComponentTrimmingControls<'_, '_> {
    /// Borrow the original trim settings. Callers cannot replace or widen the controls used by delegation.
    pub fn options(&self) -> &ComponentTrimmingOptions {
        self.options
    }

    /// Borrow the original operation-wide query and row limits, including mandatory postvalidation limits.
    pub fn limits(&self) -> &ComponentStrategyLimits {
        self.limits
    }

    /// Run the built-in algorithm with these same controls and rankers. The shared ledger counts every call.
    /// Return its geometry and known pass/construction/completion facts for a wrapping whole trimmer.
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
                search_complete: Some(self.tracker.work.unavailable.is_empty()),
                provider_work: None,
            },
        })
    }
}

/// Independent whole-trimmer and ranking choices. Omitted strategies do not alter maintained default entry points.
#[derive(Default)]
pub struct ComponentTrimmingStrategies<'a> {
    /// Replace the complete trimming algorithm, independently of ranking hooks.
    pub trimmer: Option<&'a mut dyn ComponentWholeTrimmer>,
    /// Independent cut, component, and complete-pass rankers.
    pub rankings: ComponentRankingStrategies<'a>,
    /// Additional native query and membership-row caps.
    pub limits: ComponentStrategyLimits,
}

impl ComponentTrimmingStrategies<'_> {
    /// Return true when a supplied callback or query cap requires the checked strategy dispatcher.
    pub fn is_configured(&self) -> bool {
        self.trimmer.is_some()
            || self.rankings.cut.is_some()
            || self.rankings.component.is_some()
            || self.rankings.pass.is_some()
            || self.limits.maximum_geometry_queries.is_some()
            || self.limits.maximum_membership_evaluations.is_some()
    }
}

/// Checked outcome. A prevalidation cap can prevent all authoritative membership observations.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentStrategyOutcome {
    /// Qualified native result, or None when a cap prevented initial membership validation.
    pub trimming: Option<ComponentTrimResult>,
    /// Qualified final component measures. Reuse only with this unchanged returned geometry.
    pub component_measures: Option<Vec<MeasureEstimate>>,
    /// Actual coordinator work and optional opaque work, even when no result was qualified.
    pub work: ComponentStrategyWork,
}

/// Run custom component strategies on finite prepared evidence without evaluating a design model.
///
/// Validate finite full-design rows, aligned labels, scores, domains, and optional protected rows.
/// Read measures only when a ranker requests them or when recording the selected output.
/// A missing trial/proof stays unavailable. An original callback error propagates unchanged.
/// Whole-trimmer output must preserve domains, prove whole-set containment, and preserve protected rows.
/// Unknown external completion remains explicit and cannot certify convergence.
pub fn trim_components_with_strategies(
    input: ComponentTrimmingInput<'_>,
    options: &ComponentTrimmingOptions,
    rng: &mut impl RngCore,
    ordering: Option<&mut dyn BoxOrdering>,
    strategies: &mut ComponentTrimmingStrategies<'_>,
) -> Result<ComponentStrategyOutcome> {
    let native_timings_available = strategies.trimmer.is_none();
    validate_input(input, options)?;
    let exclude = input.acceptable.mapv(|value| !value);
    let orders = trimming_order_with(exclude.view(), input.scores, options.order, rng, ordering)?;
    let mut tracker = Tracker::new(options, &strategies.limits);
    let mut prepared_regions = Vec::with_capacity(input.regions.len());
    for (component, region) in input.regions.iter().enumerate() {
        let prepared = if region.needs_initial_evidence() {
            let local = input
                .samples
                .select(Axis(1), &input.layout.indices()[component]);
            tracker.attach_evidence(region, local.view())
        } else {
            Ok(region.clone())
        };
        match prepared {
            Ok(region) => prepared_regions.push(region),
            Err(ComponentStrategyError::Callback(error)) => return Err(error),
            Err(ComponentStrategyError::GeometryUnavailable(status)) => {
                tracker.note(status);
                return Ok(ComponentStrategyOutcome {
                    trimming: None,
                    component_measures: None,
                    work: tracker.work,
                });
            }
        }
    }
    let input = ComponentTrimmingInput {
        regions: &prepared_regions,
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
    let initial = match memberships(input.regions, input, &mut tracker) {
        Ok(value) => value,
        Err(ComponentStrategyError::Callback(error)) => return Err(error),
        Err(ComponentStrategyError::GeometryUnavailable(status)) => {
            tracker.note(status);
            return Ok(ComponentStrategyOutcome {
                trimming: None,
                component_measures: None,
                work: tracker.work,
            });
        }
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
    let initial_state = State {
        regions: input.regions.to_vec(),
        inside: initial_inside,
        diagnostics: Vec::new(),
        cuts: Vec::new(),
    };
    let mut selected = initial_state.clone();
    let mut external_completion = Some(true);
    if let Some(trimmer) = strategies.trimmer.as_mut() {
        let output = {
            let mut controls = ComponentTrimmingControls {
                options,
                limits: &strategies.limits,
                rankings: &mut strategies.rankings,
                tracker: &mut tracker,
            };
            trimmer.trim(&request, &mut controls, rng)?
        };
        validate_external_work(&output.work, options)?;
        external_completion = output.work.search_complete;
        tracker.work.external = Some(output.work);
        match validate_output(&output.candidate_regions, input, had_viable, &mut tracker) {
            Ok(inside) => {
                selected = State {
                    regions: output.candidate_regions,
                    inside,
                    diagnostics: Vec::new(),
                    cuts: Vec::new(),
                }
            }
            Err(ComponentStrategyError::Callback(error)) => return Err(error),
            Err(ComponentStrategyError::GeometryUnavailable(status)) => tracker.note(status),
        }
    } else {
        match native_trim_with_initial(
            &request,
            options,
            &mut strategies.rankings,
            &mut tracker,
            initial,
        ) {
            Ok(value) => selected = value,
            Err(ComponentStrategyError::Callback(error)) => return Err(error),
            Err(ComponentStrategyError::GeometryUnavailable(status)) => tracker.note(status),
        }
    }
    // Evidence attachment belongs to mandatory output validation. The workflow must not repeat it
    // outside these caps. A failed attachment cannot promote partly validated custom output.
    let refreshed = selected
        .regions
        .iter()
        .enumerate()
        .map(|(component, region)| {
            if matches!(region, Region::BoundingBox(_))
                && selected.cuts.iter().any(|cut| cut.component == component)
            {
                // The selected full box update already merged every supplied row with prior evidence.
                return Ok(region.clone());
            }
            let local = input
                .samples
                .select(Axis(1), &input.layout.indices()[component]);
            tracker.attach_evidence(region, local.view())
        })
        .collect::<ComponentStrategyResult<Vec<_>>>();
    match refreshed {
        Ok(regions) => selected.regions = regions,
        Err(ComponentStrategyError::Callback(error)) => return Err(error),
        Err(ComponentStrategyError::GeometryUnavailable(status)) => {
            tracker.note(status);
            selected = initial_state;
        }
    }
    let measured = (|| {
        let values = selected
            .regions
            .iter()
            .map(|region| tracker.measure(region, false))
            .collect::<ComponentStrategyResult<Vec<_>>>()?;
        let summary = summarize_measures(&values, input, &selected.inside, None)?;
        Ok::<_, ComponentStrategyError>((values, summary.weighted))
    })();
    let (component_measures, measure) = match measured {
        Ok((values, weighted)) => (Some(values), Some(weighted)),
        Err(ComponentStrategyError::Callback(error)) => return Err(error),
        Err(ComponentStrategyError::GeometryUnavailable(status)) => {
            tracker.note(status);
            (None, None)
        }
    };
    let counts = Counts::new(input, &selected.inside, &selected.inside, &selected.inside);
    let status = if tracker
        .work
        .unavailable
        .contains(&GeometryStatus::WorkLimit)
    {
        ComponentTrimStatus::WorkLimit
    } else if !tracker.work.unavailable.is_empty() {
        ComponentTrimStatus::GeometryUnavailable
    } else if external_completion != Some(true) {
        ComponentTrimStatus::CompletionUnavailable
    } else if counts.viable == 0 {
        ComponentTrimStatus::NoViableEvidence
    } else {
        ComponentTrimStatus::Complete
    };
    let viable_volume = crate::components::viable_box_volume(
        input.samples,
        &Array1::from_shape_fn(input.samples.nrows(), |row| {
            selected.inside[row] && input.acceptable[row] && input.useful[row]
        }),
    )?;
    let mut applied_box_components = Vec::new();
    for cut in &selected.cuts {
        if matches!(selected.regions[cut.component], Region::BoundingBox(_))
            && !applied_box_components.contains(&cut.component)
        {
            applied_box_components.push(cut.component);
        }
    }
    let result = ComponentTrimResult {
        applied_box_components,
        timings: native_timings_available.then(|| tracker.timings.clone()),
        candidate_regions: selected.regions,
        is_inside: selected.inside,
        measure,
        retained_viable: counts.viable,
        viable_volume: Some(viable_volume),
        residual_exclusions: counts.residual,
        passes_completed: tracker.work.passes_completed,
        candidates_evaluated: tracker.work.trial_regions + tracker.work.final_regions,
        trial_membership_requests: tracker.trial_membership_requests,
        trial_membership_rows: tracker.trial_membership_rows,
        trial_membership_classification_calls: tracker.trial_membership_classification_calls,
        search_complete: status == ComponentTrimStatus::Complete,
        status,
        geometry_status: tracker.work.unavailable.first().copied(),
        diagnostics: options.retain_diagnostics.then_some(selected.diagnostics),
    };
    Ok(ComponentStrategyOutcome {
        trimming: Some(result),
        component_measures,
        work: tracker.work,
    })
}

/// Maintain counted native geometry calls and their operation-wide limits.
struct Tracker {
    options: ComponentTrimmingOptions,
    limits: ComponentStrategyLimits,
    work: ComponentStrategyWork,
    timings: TrimmingTimings,
    trial_membership_requests: usize,
    trial_membership_rows: usize,
    trial_membership_classification_calls: usize,
}

impl Tracker {
    /// Start one empty observed-work ledger with the caller's unchanged controls.
    fn new(options: &ComponentTrimmingOptions, limits: &ComponentStrategyLimits) -> Self {
        Self {
            options: options.clone(),
            limits: limits.clone(),
            work: ComponentStrategyWork::default(),
            timings: TrimmingTimings::default(),
            trial_membership_requests: 0,
            trial_membership_rows: 0,
            trial_membership_classification_calls: 0,
        }
    }
    /// Retain a distinct unavailable reason in encounter order.
    fn note(&mut self, status: GeometryStatus) {
        if !self.work.unavailable.contains(&status) {
            self.work.unavailable.push(status);
        }
    }
    /// Admit and count one explicit region operation before invoking it.
    fn query(&mut self, region: &Region) -> ComponentStrategyResult<()> {
        if self
            .limits
            .maximum_geometry_queries
            .is_some_and(|cap| self.work.geometry_queries >= cap)
        {
            return Err(missing(GeometryStatus::WorkLimit));
        }
        self.work.geometry_queries += 1;
        if region.as_dynamic().is_some() {
            self.work.provider_operations.push(None);
        }
        Ok(())
    }
    /// Check completed rows and unresolved reservations before admitting more rows.
    fn check_membership(&self, rows: usize) -> ComponentStrategyResult<()> {
        let total = self
            .work
            .membership_evaluations
            .checked_add(self.work.membership_rows_reserved)
            .and_then(|total| total.checked_add(rows))
            .ok_or_else(|| missing(GeometryStatus::WorkLimit))?;
        if self
            .limits
            .maximum_membership_evaluations
            .is_some_and(|cap| total > cap)
        {
            return Err(missing(GeometryStatus::WorkLimit));
        }
        Ok(())
    }
    /// Admit one outer query and reserve its known internal classification cost before entry.
    fn admit_membership(
        &mut self,
        region: &Region,
        operation: ComponentMembershipOperation,
        rows: usize,
        calls: usize,
    ) -> ComponentStrategyResult<usize> {
        self.check_membership(rows)?;
        self.query(region)?;
        self.work.membership_rows_reserved += rows;
        let index = self.work.membership_admissions.len();
        self.work
            .membership_admissions
            .push(ComponentMembershipAdmission {
                operation,
                rows_admitted: rows,
                classification_calls_admitted: calls,
                completed_rows: None,
                completed_classification_calls: None,
            });
        Ok(index)
    }
    /// Release a successful operation's reservation and retain its observed returned rows and calls.
    fn complete_membership(&mut self, index: usize, rows: usize, calls: usize) {
        let admission = &mut self.work.membership_admissions[index];
        self.work.membership_rows_reserved -= admission.rows_admitted;
        self.work.membership_evaluations += rows;
        admission.completed_rows = Some(rows);
        admission.completed_classification_calls = Some(calls);
    }
    /// Admit classified rows before the explicit call. Failed calls do not claim returned rows.
    fn classify(
        &mut self,
        region: &Region,
        samples: ArrayView2<'_, f64>,
    ) -> ComponentStrategyResult<Array1<bool>> {
        let admission = self.admit_membership(
            region,
            ComponentMembershipOperation::Classification,
            samples.nrows(),
            1,
        )?;
        self.work.classification_calls += 1;
        let result = region.classify(samples)?;
        self.complete_membership(admission, samples.nrows(), 1);
        Ok(result.is_inside)
    }
    /// Return optional exact box or guarded hull labels after admitting all known helper work.
    /// Finite local samples and aligned retained labels follow the region helper's fallback contract.
    /// Pure preparation and fallback perform no membership work. Other regions never invoke providers here.
    fn trial_membership(
        &mut self,
        source: &Region,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
    ) -> ComponentStrategyResult<Option<Array1<bool>>> {
        self.trial_membership_requests += 1;
        let Some(work) =
            source.trimming_trial_work(samples, retained, &self.options.geometry_work)?
        else {
            return Ok(None);
        };
        let constructions = self
            .work
            .trial_regions
            .checked_add(self.work.final_regions)
            .and_then(|count| count.checked_add(work.region_constructions))
            .ok_or_else(|| missing(GeometryStatus::WorkLimit))?;
        if self
            .options
            .maximum_candidates
            .is_some_and(|cap| constructions > cap)
        {
            return Err(missing(GeometryStatus::WorkLimit));
        }
        let admission = self.admit_membership(
            source,
            ComponentMembershipOperation::TrialMembership,
            work.membership_rows,
            work.classification_calls,
        )?;
        self.work.trial_regions += work.region_constructions;
        let labels = source.trimming_trial_membership_with_policy(
            samples,
            retained,
            &self.options.geometry_work,
        )?;
        let completed = usize::from(labels.is_some());
        self.complete_membership(
            admission,
            completed * work.membership_rows,
            completed * work.classification_calls,
        );
        self.work.classification_calls += completed * work.classification_calls;
        self.trial_membership_rows += completed * work.membership_rows;
        self.trial_membership_classification_calls += completed * work.classification_calls;
        Ok(labels)
    }
    /// Attach final evidence under the same caps. A hull also classifies its appended boundary vertices.
    fn attach_evidence(
        &mut self,
        region: &Region,
        samples: ArrayView2<'_, f64>,
    ) -> ComponentStrategyResult<Region> {
        let attachment_rows = if region.as_dynamic().is_some() {
            samples.nrows()
        } else {
            region.evidence_classification_rows(samples)?
        };
        let calls = usize::from(!matches!(region, Region::BoundingBox(_)));
        let admission = self.admit_membership(
            region,
            ComponentMembershipOperation::EvidenceAttachment,
            attachment_rows,
            calls,
        )?;
        let result = region.with_evidence(samples)?;
        self.complete_membership(admission, attachment_rows, calls);
        self.work.classification_calls += calls;
        Ok(result)
    }
    /// Admit one actual trial or final construction under the shared candidate cap.
    fn apply(
        &mut self,
        source: &Region,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        cut: &RegionCut,
        trial: bool,
    ) -> ComponentStrategyResult<Region> {
        if self
            .options
            .maximum_candidates
            .is_some_and(|cap| self.work.trial_regions + self.work.final_regions >= cap)
        {
            return Err(missing(GeometryStatus::WorkLimit));
        }
        let rows = if source.as_dynamic().is_some() {
            0
        } else {
            source.trimming_classification_rows(
                samples,
                retained,
                std::slice::from_ref(cut),
                trial,
                &self.options.geometry_work,
            )?
        };
        let calls = usize::from(rows > 0 && !matches!(source, Region::BoundingBox(_)));
        let admission = if source.as_dynamic().is_some() {
            // Opaque application has no known coordinator classification. Its private work stays optional.
            self.query(source)?;
            None
        } else {
            Some(self.admit_membership(
                source,
                ComponentMembershipOperation::CutApplication,
                rows,
                calls,
            )?)
        };
        if trial {
            self.work.trial_regions += 1;
        } else {
            self.work.final_regions += 1;
        }
        let result = source.apply_trimming_trial(
            samples,
            retained,
            cut,
            trial,
            &self.options.geometry_work,
        )?;
        if let Some(index) = admission {
            self.complete_membership(index, rows, calls);
            self.work.classification_calls += calls;
        }
        Ok(result)
    }
    /// Admit native proposal masks before classification; dynamic proposal work remains provider evidence.
    /// Return the region's proposals without changing direction order or provider invocation counts.
    fn propose(
        &mut self,
        region: &Region,
        samples: ArrayView2<'_, f64>,
        target: usize,
        keep: ArrayView1<'_, bool>,
    ) -> ComponentStrategyResult<Vec<designopt_regions::TrimmingProposal>> {
        let propose_start = Instant::now();
        let result = (|| {
            let rows = if region.as_dynamic().is_some() {
                0
            } else {
                region.proposal_classification_rows(
                    samples,
                    target,
                    keep,
                    &self.options.planar,
                    &self.options.corner,
                    &self.options.geometry_work,
                )?
            };
            let calls = if samples.nrows() == 0 {
                0
            } else {
                rows / samples.nrows()
            };
            let admission = if region.as_dynamic().is_some() {
                self.query(region)?;
                None
            } else {
                Some(self.admit_membership(
                    region,
                    ComponentMembershipOperation::ProposalMasks,
                    rows,
                    calls,
                )?)
            };
            let result = region.propose_trimming(
                samples,
                target,
                keep,
                &self.options.planar,
                &self.options.corner,
                &self.options.geometry_work,
            )?;
            if let Some(index) = admission {
                self.complete_membership(index, rows, calls);
                self.work.classification_calls += calls;
            }
            Ok(result)
        })();
        self.timings.propose += propose_start.elapsed().as_secs_f64();
        result
    }
    /// Request one finite measure with a remaining-row cap. Exact measures still work with zero row budget.
    fn measure(
        &mut self,
        region: &Region,
        trial: bool,
    ) -> ComponentStrategyResult<MeasureEstimate> {
        let mut options = self.options.measure.clone();
        // Resolve evidence-derived defaults before reserving rows or invoking a provider.
        let sample_count = options
            .number_samples
            .unwrap_or_else(|| region.default_measure_samples());
        options.number_samples = Some(sample_count);
        if let Some(cap) = self.limits.maximum_membership_evaluations {
            let remaining = cap
                .saturating_sub(self.work.membership_evaluations)
                .saturating_sub(self.work.membership_rows_reserved);
            options.maximum_evaluations = Some(
                options
                    .maximum_evaluations
                    .map_or(remaining, |old| old.min(remaining)),
            );
        }
        // Exact geometry can succeed without rows. A generic fallback first checks its full row cap.
        // Reserve its possible rows only when that fallback can enter classification.
        let generic = region
            .as_dynamic()
            .is_none_or(|dynamic| !dynamic.capabilities().measure);
        let fallback_rows = if generic
            && options
                .maximum_evaluations
                .is_none_or(|cap| sample_count <= cap)
        {
            sample_count
        } else {
            0
        };
        let admission = if generic {
            Some(self.admit_membership(
                region,
                ComponentMembershipOperation::Measure,
                fallback_rows,
                usize::from(fallback_rows > 0),
            )?)
        } else {
            self.query(region)?;
            None
        };
        self.work.measure_requests += 1;
        self.work.trial_measure_requests += usize::from(trial);
        let value = estimate_measure(region, &options, &self.options.geometry_work)?;
        if let Some(index) = admission {
            let calls = usize::from(!value.exact && !value.cache_hit && value.evaluations > 0);
            self.complete_membership(index, value.evaluations, calls);
            self.work.classification_calls += calls;
        } else {
            self.check_membership(value.evaluations).map_err(|_| {
                ComponentStrategyError::from(invalid(
                    "measure provider exceeded its supplied membership cap",
                ))
            })?;
            self.work.membership_evaluations += value.evaluations;
        }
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
        self.query(proposed)?;
        self.work.containment_queries += 1;
        if let Some(dynamic) = proposed.as_dynamic() {
            let evidence = dynamic.geometry_subset_evidence(source, &self.options.geometry_work)?;
            if let Some(observation) = self.work.provider_operations.last_mut() {
                *observation = evidence.work;
            }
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

/// One concrete complete pass, with actual row membership.
#[derive(Clone)]
struct State {
    regions: Vec<Region>,
    inside: Array1<bool>,
    diagnostics: Vec<ComponentCutRecord>,
    cuts: Vec<ComponentPassCut>,
}

/// Native-only replay state after a selected cut, including the complete retained evidence.
#[derive(Clone)]
struct StrategyPassPrefix {
    regions: Vec<Rc<Region>>,
    inside: Array1<bool>,
    diagnostics: Vec<ComponentCutRecord>,
    cuts: Vec<ComponentPassCut>,
    component_inside: Vec<Rc<Array1<bool>>>,
    region_tokens: Vec<usize>,
}

/// Before its first departure, protecting an anchor cannot change the built-in decisions.
struct StrategyPassReplay {
    exit_step: Vec<usize>,
    states: Vec<(usize, StrategyPassPrefix)>,
}

/// Pure sample counts. They do not request geometric measures.
#[derive(Clone)]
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
    fn new(
        input: ComponentTrimmingInput<'_>,
        inside: &Array1<bool>,
        local: &Array1<bool>,
        local_before: &Array1<bool>,
    ) -> Self {
        let n = input.samples.nrows();
        Self {
            viable: (0..n)
                .filter(|&i| inside[i] && input.acceptable[i] && input.useful[i])
                .count(),
            residual: (0..n)
                .filter(|&i| inside[i] && !input.acceptable[i])
                .count(),
            removed: (0..n)
                .filter(|&i| !inside[i] && !input.acceptable[i])
                .count(),
            nonexcluded: (0..n).filter(|&i| inside[i] && input.acceptable[i]).count(),
            local_viable: (0..n)
                .filter(|&i| local[i] && input.acceptable[i] && input.useful[i])
                .count(),
            local_removed: (0..n)
                .filter(|&i| local_before[i] && !local[i] && !input.acceptable[i])
                .count(),
            local_nonexcluded: (0..n).filter(|&i| local[i] && input.acceptable[i]).count(),
        }
    }
    /// Return the source default finite lexicographic cut ranking.
    fn cut_rank(&self) -> Vec<f64> {
        vec![
            self.viable as f64,
            -(self.residual as f64),
            self.local_removed as f64,
            self.local_viable as f64,
            self.local_nonexcluded as f64,
        ]
    }
    /// Return the source default finite lexicographic complete-pass ranking.
    fn pass_rank(&self) -> Vec<f64> {
        vec![
            self.viable as f64,
            -(self.residual as f64),
            self.nonexcluded as f64,
        ]
    }
}

/// One proposal and its per-trial-only lazy caches. No snapshot identifier enables cross-trial reuse.
struct Candidate {
    keeps_anchor: bool,
    component: usize,
    target: usize,
    anchor: Option<usize>,
    source: Region,
    cut: RegionCut,
    local: Array2<f64>,
    retained: Array1<bool>,
    inside: Array1<bool>,
    component_inside: Array1<bool>,
    counts: Counts,
    trial: Option<ComponentStrategyResult<Region>>,
    measures: Option<ComponentStrategyResult<ComponentStrategyMeasures>>,
}

impl Candidate {
    /// Build trial=true once. Both available and unavailable results remain local to this proposal.
    fn trial(&mut self, tracker: &mut Tracker) -> ComponentStrategyResult<Region> {
        if self.trial.is_none() {
            self.trial = Some(tracker.apply(
                &self.source,
                self.local.view(),
                self.retained.view(),
                &self.cut,
                true,
            ));
        }
        self.trial
            .as_ref()
            .expect("trial cache initialized")
            .clone()
    }
    /// Compute both measures once, building this trial only if its geometry is needed.
    fn measured(
        &mut self,
        current: &[Region],
        input: ComponentTrimmingInput<'_>,
        tracker: &mut Tracker,
    ) -> ComponentStrategyResult<ComponentStrategyMeasures> {
        if self.measures.is_none() {
            let result = (|| {
                let trial = self.trial(tracker)?;
                let mut product = current.to_vec();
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
}

/// Run the native greedy algorithm from checked orders, including fresh initial membership observations.
fn native_trim(
    request: &ComponentTrimmerRequest<'_>,
    options: &ComponentTrimmingOptions,
    rankers: &mut ComponentRankingStrategies<'_>,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<State> {
    let initial = memberships(request.input.regions, request.input, tracker)?;
    native_trim_with_initial(request, options, rankers, tracker, initial)
}

/// Examine configured order/anchor passes. Keep the first exact rank tie and preserve valid partial work.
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
    let mut best = State {
        regions: input.regions.to_vec(),
        inside: initial_inside.clone(),
        diagnostics: Vec::new(),
        cuts: Vec::new(),
    };
    if !(0..rows).any(|i| initial_inside[i] && viable[i]) {
        return Ok(best);
    }
    let local_points: Vec<Array2<f64>> = input
        .layout
        .indices()
        .iter()
        .map(|indices| input.samples.select(Axis(1), indices))
        .collect();
    // Custom rankers and providers keep every observable call. Operation caps keep their
    // existing physical schedule. Only uncapped, deterministic native passes use replay.
    let reuse_enabled = options.ranking == ComponentCutRanking::SampleCounts
        && rankers.cut.is_none()
        && rankers.component.is_none()
        && rankers.pass.is_none()
        && options.maximum_candidates.is_none()
        && tracker.limits.maximum_geometry_queries.is_none()
        && tracker.limits.maximum_membership_evaluations.is_none()
        && input
            .regions
            .iter()
            .all(|region| !matches!(region, Region::Dynamic(_)));
    let replay_enabled = reuse_enabled && options.passes != TrimmingPasses::Single;
    let mut replays: Vec<Option<StrategyPassReplay>> =
        (0..request.orders.len()).map(|_| None).collect();
    let mut proposal_cache = ProposalCache::new();
    let mut next_region_token = input.regions.len();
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
        if options.passes == TrimmingPasses::Reduced && anchor.is_some_and(|i| seen[i]) {
            continue;
        }
        let mut anchor_best: Option<(Vec<f64>, Array1<bool>)> = None;
        for (order_index, order) in request.orders.iter().enumerate() {
            if tracker
                .options
                .maximum_passes
                .is_some_and(|cap| tracker.work.passes_completed >= cap)
            {
                tracker.note(GeometryStatus::WorkLimit);
                break 'passes;
            }
            let mut state = State {
                regions: input.regions.to_vec(),
                inside: initial_inside.clone(),
                diagnostics: Vec::new(),
                cuts: Vec::new(),
            };
            let mut local_inside = initial.clone();
            let mut region_tokens: Vec<usize> = (0..input.regions.len()).collect();
            let mut first_step = 0usize;
            if replay_enabled && let Some(anchor) = anchor {
                let replay = replays[order_index]
                    .as_ref()
                    .expect("unanchored pass ran first");
                first_step = replay.exit_step[anchor];
                let prefix = &replay
                    .states
                    .iter()
                    .rev()
                    .find(|(step, _)| *step <= first_step)
                    .expect("initial prefix is retained")
                    .1;
                state = State {
                    regions: prefix
                        .regions
                        .iter()
                        .map(|region| region.as_ref().clone())
                        .collect(),
                    inside: prefix.inside.clone(),
                    diagnostics: prefix.diagnostics.clone(),
                    cuts: prefix.cuts.clone(),
                };
                for cut in &mut state.cuts {
                    cut.anchor = Some(anchor);
                }
                for diagnostic in &mut state.diagnostics {
                    diagnostic.anchor = Some(anchor);
                }
                local_inside = prefix
                    .component_inside
                    .iter()
                    .map(|mask| mask.as_ref().clone())
                    .collect();
                region_tokens = prefix.region_tokens.clone();
            }
            let record_replay = replay_enabled && anchor.is_none();
            let mut shared_regions: Vec<Rc<Region>> = if record_replay {
                state.regions.iter().cloned().map(Rc::new).collect()
            } else {
                Vec::new()
            };
            let mut shared_members: Vec<Rc<Array1<bool>>> = if record_replay {
                local_inside.iter().cloned().map(Rc::new).collect()
            } else {
                Vec::new()
            };
            if record_replay {
                replays[order_index] = Some(StrategyPassReplay {
                    exit_step: vec![order.len(); rows],
                    states: vec![(
                        0,
                        StrategyPassPrefix {
                            regions: shared_regions.clone(),
                            inside: state.inside.clone(),
                            diagnostics: state.diagnostics.clone(),
                            cuts: state.cuts.clone(),
                            component_inside: shared_members.clone(),
                            region_tokens: region_tokens.clone(),
                        },
                    )],
                });
            }
            for (step, &target) in order.iter().enumerate().skip(first_step) {
                if !state.inside[target] {
                    continue;
                }
                let rank_start = Instant::now();
                let previous_propose = tracker.timings.propose;
                let previous_apply = tracker.timings.apply;
                let mut choices: Vec<(Vec<f64>, Candidate)> = Vec::new();
                for (component, component_members) in local_inside.iter().enumerate() {
                    let local = &local_points[component];
                    let indices: Vec<usize> = (0..rows).filter(|&i| component_members[i]).collect();
                    let Some(target_local) = indices.iter().position(|&i| i == target) else {
                        continue;
                    };
                    let members = local.select(Axis(0), &indices);
                    let keep =
                        Array1::from_iter(indices.iter().map(|&i| state.inside[i] && viable[i]));
                    let key =
                        (reuse_enabled && exact_masks(&state.regions[component])).then(|| {
                            ProposalCacheKey::new(
                                region_tokens[component],
                                target,
                                component_members,
                                &Array1::from_shape_fn(rows, |row| {
                                    state.inside[row] && viable[row]
                                }),
                            )
                        });
                    let cached = key
                        .as_ref()
                        .and_then(|key| proposal_cache.get(key))
                        .cloned();
                    let reused = cached.is_some();
                    let proposed = if let Some(proposals) = cached {
                        Ok(proposals)
                    } else {
                        let proposed = tracker.propose(
                            &state.regions[component],
                            members.view(),
                            target_local,
                            keep.view(),
                        );
                        if let (Some(key), Ok(proposals)) = (key, &proposed) {
                            proposal_cache.insert(key, proposals.clone());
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
                    let mut selected: Option<(Vec<f64>, Candidate)> = None;
                    for proposal in proposals {
                        tracker.work.proposals_considered += 1;
                        if proposal.removal.len() != indices.len() {
                            return Err(invalid(
                                "proposal mask does not align with current component members",
                            )
                            .into());
                        }
                        let mut retained = component_members.clone();
                        for (j, &i) in indices.iter().enumerate() {
                            retained[i] &= !proposal.removal[j];
                        }
                        let product =
                            Array1::from_shape_fn(rows, |i| state.inside[i] && retained[i]);
                        let counts = Counts::new(input, &product, &retained, component_members);
                        let mut candidate = Candidate {
                            keeps_anchor: false,
                            component,
                            target,
                            anchor,
                            source: state.regions[component].clone(),
                            cut: proposal.cut,
                            local: local.clone(),
                            retained: retained.clone(),
                            inside: product,
                            component_inside: retained,
                            counts,
                            trial: None,
                            measures: None,
                        };
                        if !exact_masks(&candidate.source) {
                            match (|| {
                                let labels = if let Some(labels) = tracker.trial_membership(
                                    &candidate.source,
                                    candidate.local.view(),
                                    candidate.retained.view(),
                                )? {
                                    labels
                                } else {
                                    let trial = candidate.trial(tracker)?;
                                    tracker.classify(&trial, local.view())?
                                };
                                candidate.component_inside = Array1::from_shape_fn(rows, |i| {
                                    component_members[i] && labels[i]
                                });
                                candidate.inside = Array1::from_shape_fn(rows, |i| {
                                    state.inside[i] && candidate.component_inside[i]
                                });
                                candidate.counts = Counts::new(
                                    input,
                                    &candidate.inside,
                                    &candidate.component_inside,
                                    component_members,
                                );
                                Ok::<_, ComponentStrategyError>(())
                            })() {
                                Ok(()) => {}
                                Err(error) => {
                                    unavailable_or_error(error, tracker)?;
                                    continue;
                                }
                            }
                        }
                        candidate.keeps_anchor = anchor.is_none_or(|row| {
                            !component_members[row] || candidate.component_inside[row]
                        });
                        if !safe_membership(input, &candidate.inside, target, None) {
                            continue;
                        }
                        let rank = match rank_cut(
                            &mut candidate,
                            &state.regions,
                            input,
                            &mut rankers.cut,
                            options,
                            tracker,
                        ) {
                            Ok(value) => value,
                            Err(error) => {
                                unavailable_or_error(error, tracker)?;
                                continue;
                            }
                        };
                        if selected.as_ref().is_none_or(|(old, previous)| {
                            (candidate.keeps_anchor & !previous.keeps_anchor)
                                || (candidate.keeps_anchor == previous.keeps_anchor && rank > *old)
                        }) {
                            selected = Some((rank, candidate));
                        }
                    }
                    if let Some((_, mut candidate)) = selected {
                        match rank_cut(
                            &mut candidate,
                            &state.regions,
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
                    let accepted = (|| {
                        let region = tracker.apply(
                            &candidate.source,
                            candidate.local.view(),
                            candidate.retained.view(),
                            &candidate.cut,
                            false,
                        )?;
                        if !tracker.subset(&region, &candidate.source)? {
                            return Err(missing(GeometryStatus::ArithmeticUnavailable));
                        }
                        let labels = tracker.classify(&region, candidate.local.view())?;
                        let local = Array1::from_shape_fn(rows, |i| {
                            local_inside[component][i] && labels[i]
                        });
                        let product = Array1::from_shape_fn(rows, |i| state.inside[i] && local[i]);
                        let required_anchor = anchor
                            .filter(|&row| candidate.keeps_anchor && local_inside[component][row]);
                        if !safe_membership(input, &product, target, required_anchor) {
                            return Ok(None);
                        }
                        Ok::<_, ComponentStrategyError>(Some((region, local, product)))
                    })();
                    tracker.timings.apply += apply_start.elapsed().as_secs_f64();
                    match accepted {
                        Ok(Some((region, local, product))) => {
                            if record_replay {
                                let replay =
                                    replays[order_index].as_mut().expect("recording prefix");
                                for row in 0..rows {
                                    if state.inside[row] && !product[row] {
                                        replay.exit_step[row] = step;
                                    }
                                }
                            }
                            state.regions[component] = region;
                            region_tokens[component] = next_region_token;
                            next_region_token = next_region_token
                                .checked_add(1)
                                .ok_or_else(|| invalid("component state token exhausted"))?;
                            local_inside[component] = local;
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
                                    &local_inside[component],
                                    &local_inside[component],
                                );
                                let (measure, status) = match measure_product(
                                    &state.regions,
                                    input,
                                    &state.inside,
                                    Some(component),
                                    false,
                                    tracker,
                                ) {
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
                                            state.inside[row]
                                                && input.acceptable[row]
                                                && input.useful[row]
                                        }),
                                    )?),
                                    weighted_measure: measure,
                                    measure_status: status,
                                });
                            }
                            if record_replay {
                                shared_regions[component] =
                                    Rc::new(state.regions[component].clone());
                                shared_members[component] =
                                    Rc::new(local_inside[component].clone());
                                replays[order_index]
                                    .as_mut()
                                    .expect("recording prefix")
                                    .states
                                    .push((
                                        step + 1,
                                        StrategyPassPrefix {
                                            regions: shared_regions.clone(),
                                            inside: state.inside.clone(),
                                            diagnostics: state.diagnostics.clone(),
                                            cuts: state.cuts.clone(),
                                            component_inside: shared_members.clone(),
                                            region_tokens: region_tokens.clone(),
                                        },
                                    ));
                            }
                            break;
                        }
                        Ok(None) => {}
                        Err(error) => unavailable_or_error(error, tracker)?,
                    }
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
                let mut cached = None;
                let mut load = || {
                    cached
                        .get_or_insert_with(|| {
                            measure_product(
                                &state.regions,
                                input,
                                &state.inside,
                                None,
                                true,
                                tracker,
                            )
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
                    regions: &state.regions,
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
    Ok(best)
}

/// Rank one proposal using a lazy diagnostic. Callback errors keep their original shared error.
fn rank_cut(
    candidate: &mut Candidate,
    current: &[Region],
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
        let mut load = || candidate.measured(current, input, tracker);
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
        let value = candidate.measured(current, input, tracker)?;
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
        || input
            .scores
            .iter()
            .any(|value| value.is_nan() || *value == f64::NEG_INFINITY)
        || input.protected.is_some_and(|value| value.len() != n)
        || options.maximum_passes == Some(0)
        || options.measure.number_samples == Some(0)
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

/// Require reported work under configured opaque pass/construction caps. Missing facts stay unknown otherwise.
fn validate_external_work(
    work: &ComponentExternalWork,
    options: &ComponentTrimmingOptions,
) -> Result<()> {
    if options
        .maximum_passes
        .is_some_and(|cap| work.passes_completed.is_none_or(|value| value > cap))
        || options
            .maximum_candidates
            .is_some_and(|cap| work.candidates_evaluated.is_none_or(|value| value > cap))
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
    let inside = product_labels(
        &memberships(regions, input, tracker)?,
        input.samples.nrows(),
    );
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

/// Classify every local block under operation-wide query and row caps.
fn memberships(
    regions: &[Region],
    input: ComponentTrimmingInput<'_>,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<Vec<Array1<bool>>> {
    regions
        .iter()
        .zip(input.layout.indices())
        .map(|(region, indices)| {
            tracker.classify(region, input.samples.select(Axis(1), indices).view())
        })
        .collect()
}

/// Intersect aligned component labels without further geometric work.
fn product_labels(local: &[Array1<bool>], rows: usize) -> Array1<bool> {
    Array1::from_shape_fn(rows, |i| local.iter().all(|values| values[i]))
}

/// Keep the target outside, every explicit protected row inside, and at least one viable product row.
fn safe_membership(
    input: ComponentTrimmingInput<'_>,
    inside: &Array1<bool>,
    target: usize,
    anchor: Option<usize>,
) -> bool {
    !inside[target]
        && anchor.is_none_or(|i| inside[i])
        && input
            .protected
            .is_none_or(|protected| (0..inside.len()).all(|i| !protected[i] || inside[i]))
        && (0..inside.len()).any(|i| inside[i] && input.acceptable[i] && input.useful[i])
}

/// Use certified exact masks only for concrete mask-preserving native types or explicit provider capability.
fn exact_masks(region: &Region) -> bool {
    matches!(region, Region::Planar(_) | Region::CornerRemoval(_))
        || region
            .as_dynamic()
            .is_some_and(|value| value.capabilities().exact_proposal_masks)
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
    let mut values = Vec::with_capacity(regions.len());
    for region in regions {
        values.push(tracker.measure(region, trial)?);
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

/// Record missing geometry and continue; propagate a caller failure unchanged.
fn unavailable_or_error(
    error: ComponentStrategyError,
    tracker: &mut Tracker,
) -> ComponentStrategyResult<()> {
    match error {
        ComponentStrategyError::GeometryUnavailable(status) => {
            tracker.note(status);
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
