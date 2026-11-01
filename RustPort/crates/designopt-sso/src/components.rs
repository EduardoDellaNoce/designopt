//! Grow, sample, evaluate, and trim a Cartesian product of native component regions.
//!
//! A component uses an ordered subset of full-design coordinates. Components form a disjoint complete
//! partition. Every model design combines one feasible local sample from each region.
//! Trimming removes a rejected full-design row by changing one component. Finite sampled purity does
//! not certify feasibility between sampled designs or over every Cartesian combination.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::{GrowthRateUpdate, SsoTerminationReason, TerminationFacts, TrimmingTimings};
use crate::{
    BoxGrowthAdaptation, BoxOrdering, BoxSampler, DesignLabels, GrowthAdaptation, LabelScorers,
    LeannessPolicy, OptimizationPhase, RandomProvenance, RequirementSpace, TrimmingOrderMode,
    TrimmingPasses, growth_rate_multiplier, label_evaluation_with_callbacks, trimming_order_with,
};
use designopt_core::{
    DeficitScoringPolicy, DesignBox, DesignEvaluation, DesignEvaluator, DesignOptError, Result,
    sample_box,
};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, ConvexHullRegion, CornerRemovalRegion,
    CornerTrimmingOptions, DynamicWorkEvidence, GeometryStatus, GeometryWorkPolicy,
    MeasureEstimate, MeasureOptions, PlanarRegion, PlanarTrimmingOptions, Region, RegionCut,
    RegionError, RegionResult, RegionSamplingOptions, RegionSamplingResult,
    RegionSamplingTermination, TrimmingProposal, estimate_measure, sample_region,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::{collections::HashMap, rc::Rc, time::Instant};

/// Exact proposal inputs inside one trimming call. Sample coordinates and option values stay fixed.
/// The monotonic region token changes after every applied update and is retained by replay states.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct ProposalCacheKey {
    region_token: usize,
    target: usize,
    members: Vec<bool>,
    keep: Vec<bool>,
}

impl ProposalCacheKey {
    /// Copy the two aligned masks that determine the exact proposal inputs for one native state.
    pub(crate) fn new(
        region_token: usize,
        target: usize,
        members: &Array1<bool>,
        keep: &Array1<bool>,
    ) -> Self {
        Self {
            region_token,
            target,
            members: members.to_vec(),
            keep: keep.to_vec(),
        }
    }
}

/// A call-local cache for concrete planar and corner proposals. Dynamic providers never enter it.
pub(crate) type ProposalCache = HashMap<ProposalCacheKey, Vec<TrimmingProposal>>;

/// Complete ordinary-pass state after one selected cut. Snapshots omit skipped targets.
#[derive(Clone)]
struct ComponentPassPrefix {
    regions: Vec<Rc<Region>>,
    region_tokens: Vec<usize>,
    inside: Array1<bool>,
    component_inside: Vec<Rc<Array1<bool>>>,
    measures: Vec<MeasureEstimate>,
    measure_status: Vec<Option<GeometryStatus>>,
    diagnostics: Vec<ComponentCutRecord>,
    applied_box_components: Vec<usize>,
}

/// Each row records its first departure. An anchored pass resumes before that departure.
struct ComponentPassReplay {
    exit_step: Vec<usize>,
    states: Vec<(usize, ComponentPassPrefix)>,
}

/// A complete disjoint partition of zero-based full-design column indices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ComponentLayout {
    indices: Vec<Vec<usize>>,
    dimension: usize,
}

impl ComponentLayout {
    /// Validate nonempty components that cover every column from zero through `dimension - 1` exactly once.
    /// Preserve coordinate order inside each component. Return a configuration error for gaps or overlap.
    pub fn new(indices: Vec<Vec<usize>>, dimension: usize) -> Result<Self> {
        if dimension == 0 || indices.is_empty() || indices.iter().any(Vec::is_empty) {
            return Err(DesignOptError::InvalidInput(
                "component layout needs positive dimension and nonempty components".into(),
            ));
        }
        let mut covered = vec![false; dimension];
        for component in &indices {
            for &j in component {
                if j >= dimension || covered[j] {
                    return Err(DesignOptError::InvalidInput(
                        "component indices must be in range and disjoint".into(),
                    ));
                }
                covered[j] = true;
            }
        }
        if covered.iter().any(|v| !v) {
            return Err(DesignOptError::InvalidInput(
                "component layout must cover every design variable".into(),
            ));
        }
        Ok(Self { indices, dimension })
    }
    /// Return each component's ordered zero-based full-design indices.
    pub fn indices(&self) -> &[Vec<usize>] {
        &self.indices
    }
    /// Return the number of full-design coordinates covered exactly once.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    /// Return the positive number of components.
    pub fn n_components(&self) -> usize {
        self.indices.len()
    }
    /// Project a finite design box to one component's ordered coordinates.
    /// Return an input error for a box-width mismatch or an invalid component index.
    pub fn project_box(&self, bounds: &DesignBox, component: usize) -> Result<DesignBox> {
        if bounds.dimension() != self.dimension || component >= self.indices.len() {
            return Err(DesignOptError::InvalidInput(
                "box dimension or component index differs from the layout".into(),
            ));
        }
        DesignBox::new(
            bounds.lower().select(Axis(0), &self.indices[component]),
            bounds.upper().select(Axis(0), &self.indices[component]),
        )
    }
}

/// Concrete native candidate type used when initializing regions from local boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ComponentRegionKind {
    /// Inclusive axis-aligned region.
    BoundingBox,
    /// Full-dimensional convex hull of every local box corner.
    ConvexHull,
    /// Local envelope with initially no half-space cuts.
    Planar,
    /// Local envelope with initially no strict corner cuts.
    CornerRemoval,
}

/// Initialize one region per component from a contained full-design seed box.
/// Require one kind per component. Hull seeds need positive width and complete corner enumeration.
/// Fixed coordinates remain valid seeds for the other concrete region types.
pub fn initialize_component_regions(
    initial: &DesignBox,
    domain: &DesignBox,
    layout: &ComponentLayout,
    kinds: &[ComponentRegionKind],
    policy: &GeometryWorkPolicy,
) -> Result<Vec<Region>> {
    if kinds.len() != layout.n_components()
        || initial.dimension() != layout.dimension
        || domain.dimension() != layout.dimension
    {
        return Err(DesignOptError::InvalidInput(
            "initial boxes, region kinds, and layout must agree".into(),
        ));
    }
    let mut regions = Vec::new();
    for (component, kind) in kinds.iter().enumerate() {
        let bounds = layout.project_box(domain, component)?;
        let envelope = layout.project_box(initial, component)?;
        regions.push(match kind {
            ComponentRegionKind::BoundingBox => Region::BoundingBox(
                BoundingBoxRegion::from_box(bounds, envelope).map_err(region_error)?,
            ),
            ComponentRegionKind::ConvexHull => Region::ConvexHull(
                ConvexHullRegion::from_box(bounds, envelope, policy).map_err(region_error)?,
            ),
            ComponentRegionKind::Planar => Region::Planar(
                PlanarRegion::from_box(bounds, envelope, Vec::new()).map_err(region_error)?,
            ),
            ComponentRegionKind::CornerRemoval => Region::CornerRemoval(
                CornerRemovalRegion::from_box(bounds, envelope, Vec::new())
                    .map_err(region_error)?,
            ),
        });
    }
    Ok(regions)
}

/// Construct a configured native or dynamic region for one local declared domain.
pub trait ComponentRegionFactory {
    /// Return independent geometry configuration with exactly the supplied local bounds.
    /// The initializer then calls that region's own initialize_from_box operation.
    fn create(&mut self, bounds: &DesignBox) -> RegionResult<Region>;
}

impl<F> ComponentRegionFactory for F
where
    F: FnMut(&DesignBox) -> RegionResult<Region>,
{
    /// Invoke the mutable factory without replacing its geometry by a native envelope.
    fn create(&mut self, bounds: &DesignBox) -> RegionResult<Region> {
        self(bounds)
    }
}

/// Initialize custom/native components through one shared factory or one factory per component.
/// Require a contained full-design seed and exact local domains. Each provider constructs its own candidate geometry.
/// Factory, snapshot, and initialization failures remain explicit errors; no fake native geometry is substituted.
pub fn initialize_component_regions_with_factories(
    initial: &DesignBox,
    domain: &DesignBox,
    layout: &ComponentLayout,
    factories: &mut [&mut dyn ComponentRegionFactory],
    policy: &GeometryWorkPolicy,
) -> Result<Vec<Region>> {
    if initial.dimension() != layout.dimension
        || domain.dimension() != layout.dimension
        || (factories.len() != 1 && factories.len() != layout.n_components())
    {
        return Err(DesignOptError::InvalidInput(
            "component factories and initial/domain boxes must match the layout".into(),
        ));
    }
    let shared = factories.len() == 1;
    let mut regions = Vec::new();
    for component in 0..layout.n_components() {
        let bounds = layout.project_box(domain, component)?;
        let seed = layout.project_box(initial, component)?;
        if (0..bounds.dimension())
            .any(|j| seed.lower()[j] < bounds.lower()[j] || seed.upper()[j] > bounds.upper()[j])
        {
            return Err(DesignOptError::InvalidInput(
                "initial component box must be inside its declared domain".into(),
            ));
        }
        let configured = factories[if shared { 0 } else { component }]
            .create(&bounds)
            .map_err(region_error)?;
        if configured.bounds() != &bounds {
            return Err(DesignOptError::InvalidInput(
                "component factory changed its supplied local domain".into(),
            ));
        }
        regions.push(
            configured
                .initialize_from_box(&seed, policy)
                .map_err(region_error)?,
        );
    }
    Ok(regions)
}

/// Full greedy component trimming controls. Restricted searches can select a smaller retained solution space.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentTrimmingOptions {
    /// Sample-count ranking matches the source workflow. Measure ranking is an explicit scientific alternative.
    pub ranking: ComponentCutRanking,
    /// Full examines every score order without an anchor and with every initial jointly viable anchor.
    pub passes: TrimmingPasses,
    /// Exclusion ordering. Both independently examines ascending and descending scores.
    pub order: TrimmingOrderMode,
    /// Optional hard cap on complete order/anchor passes. None preserves the full configured search.
    pub maximum_passes: Option<usize>,
    /// Optional total cap on actual trial and selected full-region constructions across the trimming call.
    /// Exact box membership can avoid trials, so this physical-work cap can admit more search.
    pub maximum_candidates: Option<usize>,
    /// Planar proposal settings used by boxes, hulls, and half-space regions.
    pub planar: PlanarTrimmingOptions,
    /// Corner proposal settings. All orientations remain the default.
    pub corner: CornerTrimmingOptions,
    /// Explicit geometry enumeration limits. A limit makes search incomplete.
    pub geometry_work: GeometryWorkPolicy,
    /// Region measure policy. Planar trial measures use a deterministic local Monte Carlo estimate.
    pub measure: MeasureOptions,
    /// Retain per-selected-cut diagnostics when true.
    pub retain_diagnostics: bool,
}

impl Default for ComponentTrimmingOptions {
    /// Preserve the full order/anchor search, all keep-plane references, and all corner orientations.
    fn default() -> Self {
        Self {
            ranking: ComponentCutRanking::SampleCounts,
            passes: TrimmingPasses::Full,
            order: TrimmingOrderMode::ScoreAscendingThenDescending,
            maximum_passes: None,
            maximum_candidates: None,
            planar: PlanarTrimmingOptions::default(),
            corner: CornerTrimmingOptions::default(),
            geometry_work: GeometryWorkPolicy::default(),
            measure: MeasureOptions::default(),
            retain_diagnostics: false,
        }
    }
}

/// Cut ranking policy. Both choices examine the same configured directions and order/anchor passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentCutRanking {
    /// Prefer global viable retention, global exclusion removal, then component-local counts.
    /// This matches the source component workflow and avoids trial measure calculations.
    SampleCounts,
    /// Prefer global viable retention, then usefulness-weighted measure, then exclusion removal.
    /// This costs more geometry work and can select different cuts.
    ViableThenMeasure,
}

/// Completion signal of the finite component trimming search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentTrimStatus {
    /// Validated opaque geometry without an external completion certificate.
    /// Separate strategy work distinguishes unknown completion from reported incomplete search.
    CompletionUnavailable,
    /// Every configured order/anchor pass completed. Residual exclusions can still remain.
    Complete,
    /// A pass, proposal, measure, or geometry work cap interrupted the configured search.
    WorkLimit,
    /// At least one needed trial geometry was numerically unavailable.
    GeometryUnavailable,
    /// No sampled design was jointly acceptable, useful, and inside the input product.
    NoViableEvidence,
}

/// One selected cut with actual full-product evidence after applying the concrete region rule.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentCutRecord {
    /// Zero-based component changed by this cut.
    pub component: usize,
    /// Zero-based rejected full-design row targeted by this cut.
    pub target: usize,
    /// Protected full-design row for this pass, or None for its unanchored pass.
    pub anchor: Option<usize>,
    /// Jointly acceptable/useful rows retained in the product after the cut.
    pub retained_viable: usize,
    /// Rejected full-design rows still inside after the cut.
    pub residual_exclusions: usize,
    /// Product measure after the cut, weighted by sampled usefulness. None means an optional measure was unavailable.
    pub weighted_measure: Option<f64>,
    /// Viable bounding-box volume weighted by its sampled viable fraction.
    pub viable_volume: Option<f64>,
    /// Unavailable optional diagnostic measure. This does not change the count-ranked search.
    pub measure_status: Option<GeometryStatus>,
}

/// Finite trimming outcome. Valid geometry and search completion are separate signals.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentTrimResult {
    /// Components whose selected native box cuts completed a full evidence update in the winning pass.
    /// This metadata is independent of detailed diagnostics and does not infer completion from bounds.
    /// Whole-trimmer output leaves this list empty and retains mandatory evidence attachment.
    pub applied_box_components: Vec<usize>,
    /// Native cut-search durations, independent of diagnostics. None means internal times are unavailable.
    /// Trial construction and requested trial measures belong to rank. Full selected updates belong to apply.
    pub timings: Option<TrimmingTimings>,
    /// Selected concrete regions. Each selected change is contained in the input geometry.
    pub candidate_regions: Vec<Region>,
    /// Actual product-membership label for every supplied sample row.
    pub is_inside: Array1<bool>,
    /// Product measure multiplied by sampled usefulness. None means the selected measure was unavailable.
    pub measure: Option<f64>,
    /// Jointly acceptable/useful rows retained by the selected product.
    pub retained_viable: usize,
    /// Sample-weighted bounding-box volume of retained viable rows.
    pub viable_volume: Option<f64>,
    /// Rejected sample rows still inside, including rows on retained boundaries.
    pub residual_exclusions: usize,
    /// Actual complete order/anchor passes executed.
    pub passes_completed: usize,
    /// Actual trial and selected full-region constructions attempted.
    pub candidates_evaluated: usize,
    /// Coordinator helper eligibility requests, including fallback and execution denied after eligibility.
    /// This is not a construction count. Opaque trimmer private work is not observed here.
    pub trial_membership_requests: usize,
    /// Rows in successfully returned exact-helper membership masks. Failed calls add no completed rows.
    pub trial_membership_rows: usize,
    /// Scored classifications confirmed by successful helper masks. Box contains contributes zero.
    pub trial_membership_classification_calls: usize,
    /// True only when every configured pass completed without unavailable work.
    pub search_complete: bool,
    /// Machine-readable search outcome.
    pub status: ComponentTrimStatus,
    /// First geometry status encountered, if any trial geometry was unavailable.
    pub geometry_status: Option<GeometryStatus>,
    /// Selected-cut records from the winning pass, or None when disabled.
    pub diagnostics: Option<Vec<ComponentCutRecord>>,
}

/// Trim a region product using full-design labels and component-local geometric proposals.
///
/// Samples have one finite full-design row each. All label and score vectors align with those rows.
/// Jointly acceptable and useful rows supply viable evidence. Rejected rows request exclusions.
/// For each score order and optional viable anchor, try every component's configured cut directions.
/// Verify actual product membership after each concrete refit; proposal masks alone are insufficient.
/// Default cut ranking uses global viable retention, global exclusion removal, and component-local counts.
/// Optional measure ranking can choose different cuts and requires a measure calculation per trial.
/// Full search repeats this greedy process for every viable anchor. It is not a global geometric optimum.
/// Work caps return valid selected geometry with `search_complete=false`; they never claim convergence.
/// Concrete boxes can rank exact refitted membership without constructing a trial region.
/// Every selected box cut is applied in full before publication, including its merged evidence.
/// A construction cap can therefore admit more search and select a different result than before this shortcut.
#[allow(clippy::too_many_arguments)] // Keep aligned sample labels and the algorithm's region inputs explicit.
pub fn trim_components(
    regions: &[Region],
    layout: &ComponentLayout,
    samples: ArrayView2<'_, f64>,
    acceptable: ArrayView1<'_, bool>,
    useful: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    options: &ComponentTrimmingOptions,
    rng: &mut impl Rng,
) -> Result<ComponentTrimResult> {
    trim_components_with_ordering(
        regions, layout, samples, acceptable, useful, scores, options, rng, None,
    )
}

/// Trim the region product with checked custom exclusion orders, or the configured built-in orders.
/// The callback receives selected scores and returns complete local permutations. Other trim contracts remain unchanged.
#[allow(clippy::too_many_arguments)]
pub fn trim_components_with_ordering(
    regions: &[Region],
    layout: &ComponentLayout,
    samples: ArrayView2<'_, f64>,
    acceptable: ArrayView1<'_, bool>,
    useful: ArrayView1<'_, bool>,
    scores: ArrayView1<'_, f64>,
    options: &ComponentTrimmingOptions,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<ComponentTrimResult> {
    validate_regions(regions, layout, None)?;
    options.planar.validate().map_err(region_error)?;
    options.corner.validate().map_err(region_error)?;
    validate_samples(samples, layout.dimension)?;
    if acceptable.len() != samples.nrows()
        || useful.len() != samples.nrows()
        || scores.len() != samples.nrows()
        || options.maximum_passes == Some(0)
    {
        return Err(DesignOptError::InvalidInput(
            "component trim arrays must align and maximum_passes must be positive".into(),
        ));
    }
    // Generate only native inputs without an explicit seed. Explicit envelopes remain authoritative.
    let prepared_regions = regions
        .iter()
        .enumerate()
        .map(|(component, region)| {
            if region.needs_initial_evidence() {
                let local = samples.select(Axis(1), &layout.indices[component]);
                region.with_evidence(local.view()).map_err(region_error)
            } else {
                Ok(region.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let regions = prepared_regions.as_slice();
    let viable = Array1::from_iter(acceptable.iter().zip(useful).map(|(&a, &u)| a && u));
    let exclude = acceptable.mapv(|v| !v);
    let orders = trimming_order_with(exclude.view(), scores, options.order, rng, ordering)?;
    let initial_component_inside =
        component_membership(regions, layout, samples).map_err(region_error)?;
    let initial_inside = intersect_membership(&initial_component_inside, samples.nrows());
    let initial_measures =
        measure_regions(regions, &options.measure, &options.geometry_work).map_err(region_error)?;
    let initial_stats = sample_statistics(
        &initial_inside,
        viable.view(),
        useful,
        exclude.view(),
        &initial_measures,
    )
    .map_err(region_error)?;
    let mut timings = TrimmingTimings::default();
    let mut best = ComponentTrimResult {
        applied_box_components: Vec::new(),
        timings: Some(TrimmingTimings::default()),
        candidate_regions: regions.to_vec(),
        is_inside: initial_inside.clone(),
        measure: Some(initial_stats.weighted_measure),
        retained_viable: initial_stats.viable,
        viable_volume: Some(viable_box_volume(
            samples,
            &Array1::from_iter((0..samples.nrows()).map(|row| initial_inside[row] && viable[row])),
        )?),
        residual_exclusions: initial_stats.residual,
        passes_completed: 0,
        candidates_evaluated: 0,
        trial_membership_requests: 0,
        trial_membership_rows: 0,
        trial_membership_classification_calls: 0,
        search_complete: true,
        status: ComponentTrimStatus::Complete,
        geometry_status: None,
        diagnostics: options.retain_diagnostics.then(Vec::new),
    };
    if initial_stats.viable == 0 {
        best.status = ComponentTrimStatus::NoViableEvidence;
        best.search_complete = false;
        return Ok(best);
    }
    if orders.is_empty() {
        return Ok(best);
    }
    // These projections do not change during the call. Reusing them preserves every row and column order.
    let local_points: Vec<Array2<f64>> = layout
        .indices
        .iter()
        .map(|indices| samples.select(Axis(1), indices))
        .collect();
    let replay_enabled = options.ranking == ComponentCutRanking::SampleCounts
        && options.passes != TrimmingPasses::Single
        && options.maximum_candidates.is_none()
        && regions
            .iter()
            .all(|region| !matches!(region, Region::Dynamic(_)));
    let mut replays: Vec<Option<ComponentPassReplay>> = (0..orders.len()).map(|_| None).collect();
    let mut proposal_cache = ProposalCache::new();
    let mut next_region_token = regions.len();
    let anchors: Vec<Option<usize>> = std::iter::once(None)
        .chain(if options.passes == TrimmingPasses::Single {
            Vec::new()
        } else {
            (0..samples.nrows())
                .filter(|&i| initial_inside[i] && viable[i])
                .map(Some)
                .collect()
        })
        .collect();
    let mut seen_viable = vec![false; samples.nrows()];
    let mut best_valid = false;
    'passes: for anchor in anchors {
        if options.passes == TrimmingPasses::Reduced && anchor.is_some_and(|i| seen_viable[i]) {
            continue;
        }
        let mut anchor_best: Option<(PassRanking, Array1<bool>)> = None;
        for (order_index, order) in orders.iter().enumerate() {
            if options
                .maximum_passes
                .is_some_and(|cap| best.passes_completed >= cap)
            {
                best.search_complete = false;
                best.status = ComponentTrimStatus::WorkLimit;
                break 'passes;
            }
            let mut current = regions.to_vec();
            let mut region_tokens: Vec<usize> = (0..regions.len()).collect();
            let mut inside = initial_inside.clone();
            let mut component_inside = initial_component_inside.clone();
            let mut current_measures = initial_measures.clone();
            let mut current_measure_status = vec![None; regions.len()];
            let mut diagnostics = Vec::new();
            let mut applied_box_components = Vec::new();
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
                current = prefix
                    .regions
                    .iter()
                    .map(|region| region.as_ref().clone())
                    .collect();
                region_tokens = prefix.region_tokens.clone();
                inside = prefix.inside.clone();
                component_inside = prefix
                    .component_inside
                    .iter()
                    .map(|mask| mask.as_ref().clone())
                    .collect();
                current_measures = prefix.measures.clone();
                current_measure_status = prefix.measure_status.clone();
                diagnostics = prefix.diagnostics.clone();
                for diagnostic in &mut diagnostics {
                    diagnostic.anchor = Some(anchor);
                }
                applied_box_components = prefix.applied_box_components.clone();
            }
            let record_replay = replay_enabled && anchor.is_none();
            // Prefixes share unchanged native components. Only a selected changed region is copied.
            let mut shared_regions: Vec<Rc<Region>> = if record_replay {
                current.iter().cloned().map(Rc::new).collect()
            } else {
                Vec::new()
            };
            let mut shared_members: Vec<Rc<Array1<bool>>> = if record_replay {
                component_inside.iter().cloned().map(Rc::new).collect()
            } else {
                Vec::new()
            };
            if record_replay {
                replays[order_index] = Some(ComponentPassReplay {
                    exit_step: vec![order.len(); samples.nrows()],
                    states: vec![(
                        0,
                        ComponentPassPrefix {
                            regions: shared_regions.clone(),
                            region_tokens: region_tokens.clone(),
                            inside: inside.clone(),
                            component_inside: shared_members.clone(),
                            measures: current_measures.clone(),
                            measure_status: current_measure_status.clone(),
                            diagnostics: diagnostics.clone(),
                            applied_box_components: applied_box_components.clone(),
                        },
                    )],
                });
            }
            for (step, &target) in order.iter().enumerate().skip(first_step) {
                if !inside[target] {
                    continue;
                }
                if !(0..samples.nrows()).any(|i| inside[i] && viable[i]) {
                    break;
                }
                let rank_start = Instant::now();
                let previous_propose = timings.propose;
                let previous_apply = timings.apply;
                let mut component_choices: Vec<SelectedCut> = Vec::new();
                for component in 0..regions.len() {
                    // Use every current member of this component as fit evidence. A row outside
                    // another component still constrains this component's own geometric boundary.
                    let row_indices: Vec<usize> = (0..samples.nrows())
                        .filter(|&i| component_inside[component][i])
                        .collect();
                    let target_local =
                        row_indices
                            .iter()
                            .position(|&i| i == target)
                            .ok_or_else(|| {
                                DesignOptError::Numerical("target row lost alignment".into())
                            })?;
                    let keep =
                        Array1::from_iter(row_indices.iter().map(|&i| inside[i] && viable[i]));
                    let local_all = &local_points[component];
                    let local = local_all.select(Axis(0), &row_indices);
                    let propose_start = Instant::now();
                    let key = matches!(
                        current[component],
                        Region::Planar(_) | Region::CornerRemoval(_)
                    )
                    .then(|| {
                        ProposalCacheKey::new(
                            region_tokens[component],
                            target,
                            &component_inside[component],
                            &Array1::from_shape_fn(samples.nrows(), |row| {
                                inside[row] && viable[row]
                            }),
                        )
                    });
                    let cached = key
                        .as_ref()
                        .and_then(|key| proposal_cache.get(key))
                        .cloned();
                    let proposals = if let Some(proposals) = cached {
                        Ok(proposals)
                    } else {
                        let proposals = current[component].propose_trimming(
                            local.view(),
                            target_local,
                            keep.view(),
                            &options.planar,
                            &options.corner,
                            &options.geometry_work,
                        );
                        if let (Some(key), Ok(proposals)) = (key, &proposals) {
                            proposal_cache.insert(key, proposals.clone());
                        }
                        proposals
                    };
                    timings.propose += propose_start.elapsed().as_secs_f64();
                    let proposals = match proposals {
                        Ok(value) => value,
                        Err(error @ RegionError::CallbackFailure { .. }) => {
                            return Err(region_error(error));
                        }
                        Err(RegionError::InvalidInput(message)) => {
                            return Err(DesignOptError::InvalidInput(message));
                        }
                        Err(RegionError::GeometryUnavailable { status, .. }) => {
                            note_unavailable(&mut best, status);
                            continue;
                        }
                    };
                    let mut selected: Option<SelectedCut> = None;
                    for proposal in proposals {
                        if !proposal.removal[target_local] {
                            continue;
                        }
                        let retained = proposal.removal.mapv(|v| !v);
                        if !retained.iter().any(|v| *v) {
                            continue;
                        }
                        let is_box = matches!(current[component], Region::BoundingBox(_));
                        let full_retained = {
                            let mut full_retained = component_inside[component].clone();
                            for (row, &index) in row_indices.iter().enumerate() {
                                full_retained[index] = retained[row];
                            }
                            full_retained
                        };
                        let (fit_samples, fit_retained) = if is_box {
                            (local_all.view(), full_retained.view())
                        } else {
                            (local.view(), retained.view())
                        };
                        best.trial_membership_requests += 1;
                        // Helpers return full-row actual membership. Their fitted construction cost is admitted first.
                        let membership = match current[component]
                            .trimming_trial_membership(
                                local_all.view(),
                                full_retained.view(),
                                &options.geometry_work,
                            ) {
                            Ok(value) => value,
                            Err(error @ RegionError::CallbackFailure { .. }) => {
                                return Err(region_error(error));
                            }
                            Err(RegionError::InvalidInput(message)) => {
                                return Err(DesignOptError::InvalidInput(message));
                            }
                            Err(RegionError::GeometryUnavailable { status, .. }) => {
                                note_unavailable(&mut best, status);
                                continue;
                            }
                        };
                        let membership_helper = membership.is_some();
                        if membership_helper {
                            // A hull helper fits one region and classifies once. A box helper does neither.
                            let is_hull = matches!(current[component], Region::ConvexHull(_));
                            if is_hull
                                && options
                                    .maximum_candidates
                                    .is_some_and(|cap| best.candidates_evaluated >= cap)
                            {
                                note_unavailable(&mut best, GeometryStatus::WorkLimit);
                                break 'passes;
                            }
                            best.candidates_evaluated += usize::from(is_hull);
                            best.trial_membership_rows += local_all.nrows();
                            best.trial_membership_classification_calls += usize::from(is_hull);
                        }
                        let trial = if membership.is_none()
                            || options.ranking == ComponentCutRanking::ViableThenMeasure
                        {
                            if options
                                .maximum_candidates
                                .is_some_and(|cap| best.candidates_evaluated >= cap)
                            {
                                note_unavailable(&mut best, GeometryStatus::WorkLimit);
                                timings.rank += (rank_start.elapsed().as_secs_f64()
                                    - (timings.propose - previous_propose)
                                    - (timings.apply - previous_apply))
                                    .max(0.0);
                                break 'passes;
                            }
                            best.candidates_evaluated += 1;
                            match current[component].apply_trimming_trial(
                                fit_samples,
                                fit_retained,
                                &proposal.cut,
                                true,
                                &options.geometry_work,
                            ) {
                                Ok(value) => Some(value),
                                Err(error @ RegionError::CallbackFailure { .. }) => {
                                    return Err(region_error(error));
                                }
                                Err(RegionError::InvalidInput(message)) => {
                                    return Err(DesignOptError::InvalidInput(message));
                                }
                                Err(RegionError::GeometryUnavailable { status, .. }) => {
                                    note_unavailable(&mut best, status);
                                    continue;
                                }
                            }
                        } else {
                            None
                        };
                        let local_inside = if let Some(labels) = membership {
                            Array1::from_shape_fn(samples.nrows(), |i| {
                                component_inside[component][i] && labels[i]
                            })
                        } else {
                            let labels = trial
                                .as_ref()
                                .expect("fallback trial was constructed")
                                .classify(local_all.view())
                                .map_err(region_error)?
                                .is_inside;
                            Array1::from_shape_fn(samples.nrows(), |i| {
                                component_inside[component][i] && labels[i]
                            })
                        };
                        let trial_inside = Array1::from_iter(
                            (0..samples.nrows()).map(|i| inside[i] && local_inside[i]),
                        );
                        if trial_inside[target] {
                            continue;
                        }
                        let retained_viable = (0..samples.nrows())
                            .filter(|&i| trial_inside[i] && viable[i])
                            .count();
                        if retained_viable == 0 {
                            continue;
                        }
                        let measure = if options.ranking == ComponentCutRanking::ViableThenMeasure {
                            match estimate_measure(
                                trial
                                    .as_ref()
                                    .expect("measure ranking constructed its trial"),
                                &options.measure,
                                &options.geometry_work,
                            ) {
                                Ok(value) => Some(value),
                                Err(error @ RegionError::CallbackFailure { .. }) => {
                                    return Err(region_error(error));
                                }
                                Err(RegionError::InvalidInput(message)) => {
                                    return Err(DesignOptError::InvalidInput(message));
                                }
                                Err(RegionError::GeometryUnavailable { status, .. }) => {
                                    note_unavailable(&mut best, status);
                                    continue;
                                }
                            }
                        } else {
                            None
                        };
                        let mut measures = current_measures.clone();
                        if let Some(value) = &measure {
                            measures[component] = value.clone();
                        }
                        let mut statistics = sample_statistics(
                            &trial_inside,
                            viable.view(),
                            useful,
                            exclude.view(),
                            &measures,
                        )
                        .map_err(region_error)?;
                        statistics.local_removed = (0..samples.nrows())
                            .filter(|&i| {
                                exclude[i] && component_inside[component][i] && !local_inside[i]
                            })
                            .count();
                        statistics.local_viable = (0..samples.nrows())
                            .filter(|&i| local_inside[i] && viable[i])
                            .count();
                        statistics.local_nonexcluded = (0..samples.nrows())
                            .filter(|&i| local_inside[i] && !exclude[i])
                            .count();
                        let keeps_anchor = anchor.is_none_or(|index| {
                            !component_inside[component][index] || local_inside[index]
                        });
                        if selected.as_ref().is_none_or(|old| {
                            (keeps_anchor & !old.keeps_anchor)
                                || (keeps_anchor == old.keeps_anchor
                                    && better_cut(&statistics, &old.statistics, options.ranking))
                        }) {
                            selected = Some(SelectedCut {
                                keeps_anchor,
                                component,
                                cut: proposal.cut,
                                region: trial,
                                refit_retained: (is_box || membership_helper)
                                    .then(|| full_retained.clone()),
                                membership_helper,
                                product_inside: trial_inside,
                                component_inside: local_inside,
                                measure,
                                statistics,
                            });
                        }
                    }
                    if let Some(selected) = selected {
                        component_choices.push(selected);
                    }
                }
                let mut selected = None;
                while !component_choices.is_empty() {
                    let mut best_index = 0;
                    for index in 1..component_choices.len() {
                        if (component_choices[index].keeps_anchor
                            & !component_choices[best_index].keeps_anchor)
                            || (component_choices[index].keeps_anchor
                                == component_choices[best_index].keeps_anchor
                                && better_cut(
                                    &component_choices[index].statistics,
                                    &component_choices[best_index].statistics,
                                    options.ranking,
                                ))
                        {
                            best_index = index;
                        }
                    }
                    let mut candidate = component_choices.remove(best_index);
                    let component = candidate.component;
                    let is_box = matches!(current[component], Region::BoundingBox(_));
                    if is_box
                        || candidate.membership_helper
                        || current[component].as_dynamic().is_some()
                    {
                        if options
                            .maximum_candidates
                            .is_some_and(|cap| best.candidates_evaluated >= cap)
                        {
                            note_unavailable(&mut best, GeometryStatus::WorkLimit);
                            timings.rank += (rank_start.elapsed().as_secs_f64()
                                - (timings.propose - previous_propose)
                                - (timings.apply - previous_apply))
                                .max(0.0);
                            break 'passes;
                        }
                        best.candidates_evaluated += 1;
                        // Immutable samples and layout reproduce the ranking projection with identical row and column order.
                        let local_all = &local_points[component];
                        // Keep the original box proposal labels without storing another copy of its sample matrix.
                        // Opaque providers keep their existing authoritative full-row final update.
                        let retained = candidate
                            .refit_retained
                            .as_ref()
                            .unwrap_or(&candidate.component_inside);
                        let apply_start = Instant::now();
                        let final_region = current[component].apply_trimming_trial(
                            local_all.view(),
                            retained.view(),
                            &candidate.cut,
                            false,
                            &options.geometry_work,
                        );
                        let final_region = match final_region {
                            Ok(value) => value,
                            Err(error @ RegionError::CallbackFailure { .. }) => {
                                return Err(region_error(error));
                            }
                            Err(RegionError::InvalidInput(message)) => {
                                return Err(DesignOptError::InvalidInput(message));
                            }
                            Err(RegionError::GeometryUnavailable { status, .. }) => {
                                timings.apply += apply_start.elapsed().as_secs_f64();
                                note_unavailable(&mut best, status);
                                continue;
                            }
                        };
                        let actual = final_region
                            .classify(local_all.view())
                            .map_err(region_error)?
                            .is_inside;
                        let local = Array1::from_shape_fn(samples.nrows(), |i| {
                            component_inside[component][i] && actual[i]
                        });
                        let product =
                            Array1::from_shape_fn(samples.nrows(), |i| inside[i] && local[i]);
                        timings.apply += apply_start.elapsed().as_secs_f64();
                        if product[target]
                            || (candidate.keeps_anchor
                                && anchor
                                    .is_some_and(|i| component_inside[component][i] && !local[i]))
                            || !(0..samples.nrows()).any(|i| product[i] && viable[i])
                        {
                            continue;
                        }
                        candidate.region = Some(final_region);
                        candidate.component_inside = local;
                        candidate.product_inside = product;
                        // Opaque trial and final providers may differ within their declared tolerances.
                        // Native box trial and full updates have the same fitted geometry.
                        if !is_box {
                            candidate.measure = None;
                        }
                        let mut measures = current_measures.clone();
                        if let Some(value) = &candidate.measure {
                            measures[component] = value.clone();
                        }
                        candidate.statistics = sample_statistics(
                            &candidate.product_inside,
                            viable.view(),
                            useful,
                            exclude.view(),
                            &measures,
                        )
                        .map_err(region_error)?;
                        if is_box && !applied_box_components.contains(&component) {
                            applied_box_components.push(component);
                        }
                    }
                    selected = Some(candidate);
                    break;
                }
                if let Some(SelectedCut {
                    keeps_anchor: _,
                    component,
                    cut: _,
                    region: trial,
                    product_inside: new_inside,
                    component_inside: new_component_inside,
                    measure: trial_measure,
                    mut statistics,
                    ..
                }) = selected
                {
                    let mut diagnostic_measure_status = None;
                    if record_replay {
                        let replay = replays[order_index].as_mut().expect("recording prefix");
                        for row in 0..samples.nrows() {
                            if inside[row] && !new_inside[row] {
                                replay.exit_step[row] = step;
                            }
                        }
                    }
                    current[component] = trial.expect("selected cut has complete applied geometry");
                    region_tokens[component] = next_region_token;
                    next_region_token = next_region_token.checked_add(1).ok_or_else(|| {
                        DesignOptError::Numerical("component state token exhausted".into())
                    })?;
                    inside = new_inside;
                    component_inside[component] = new_component_inside;
                    if let Some(value) = trial_measure {
                        current_measures[component] = value;
                        current_measure_status[component] = None;
                    } else if options.retain_diagnostics {
                        match estimate_measure(
                            &current[component],
                            &options.measure,
                            &options.geometry_work,
                        ) {
                            Ok(value) => {
                                current_measures[component] = value;
                                current_measure_status[component] = None;
                            }
                            Err(error @ RegionError::CallbackFailure { .. }) => {
                                return Err(region_error(error));
                            }
                            Err(RegionError::InvalidInput(message)) => {
                                return Err(DesignOptError::InvalidInput(message));
                            }
                            Err(RegionError::GeometryUnavailable { status, .. }) => {
                                current_measure_status[component] = Some(status)
                            }
                        }
                        statistics = sample_statistics(
                            &inside,
                            viable.view(),
                            useful,
                            exclude.view(),
                            &current_measures,
                        )
                        .map_err(region_error)?;
                    }
                    diagnostic_measure_status = diagnostic_measure_status
                        .or_else(|| current_measure_status.iter().find_map(|value| *value));
                    if options.retain_diagnostics {
                        diagnostics.push(ComponentCutRecord {
                            component,
                            target,
                            anchor,
                            retained_viable: statistics.viable,
                            residual_exclusions: statistics.residual,
                            viable_volume: Some(viable_box_volume(
                                samples,
                                &Array1::from_iter(
                                    (0..samples.nrows()).map(|row| inside[row] && viable[row]),
                                ),
                            )?),
                            weighted_measure: diagnostic_measure_status
                                .is_none()
                                .then_some(statistics.weighted_measure),
                            measure_status: diagnostic_measure_status,
                        });
                    }
                    if record_replay {
                        shared_regions[component] = Rc::new(current[component].clone());
                        shared_members[component] = Rc::new(component_inside[component].clone());
                        replays[order_index]
                            .as_mut()
                            .expect("recording prefix")
                            .states
                            .push((
                                step + 1,
                                ComponentPassPrefix {
                                    regions: shared_regions.clone(),
                                    region_tokens: region_tokens.clone(),
                                    inside: inside.clone(),
                                    component_inside: shared_members.clone(),
                                    measures: current_measures.clone(),
                                    measure_status: current_measure_status.clone(),
                                    diagnostics: diagnostics.clone(),
                                    applied_box_components: applied_box_components.clone(),
                                },
                            ));
                    }
                }
                // Remove the nested proposal and selected-application clocks from this target's ranking clock.
                timings.rank += (rank_start.elapsed().as_secs_f64()
                    - (timings.propose - previous_propose)
                    - (timings.apply - previous_apply))
                    .max(0.0);
            }
            best.passes_completed += 1;
            let statistics = sample_statistics(
                &inside,
                viable.view(),
                useful,
                exclude.view(),
                &current_measures,
            )
            .map_err(region_error)?;
            // Pass selection follows the source workflow: preserve viable rows first, remove
            // exclusions second, then retain the most nonexcluded rows. Exact ties keep the incumbent.
            let best_nonexcluded = (0..samples.nrows())
                .filter(|&i| best.is_inside[i] && !exclude[i])
                .count();
            let better = !best_valid
                || statistics.viable > best.retained_viable
                || (statistics.viable == best.retained_viable
                    && (statistics.residual < best.residual_exclusions
                        || (statistics.residual == best.residual_exclusions
                            && statistics.nonexcluded > best_nonexcluded)));
            if better {
                best_valid = true;
                best.candidate_regions = current;
                best.applied_box_components = applied_box_components;
                best.is_inside = inside.clone();
                best.measure = None;
                best.retained_viable = statistics.viable;
                best.residual_exclusions = statistics.residual;
                if options.retain_diagnostics {
                    best.diagnostics = Some(diagnostics);
                }
            }
            let rank = (
                statistics.viable,
                std::cmp::Reverse(statistics.residual),
                statistics.nonexcluded,
            );
            if anchor_best.as_ref().is_none_or(|(old, _)| rank > *old) {
                anchor_best = Some((rank, inside));
            }
        }
        if let Some((_, inside)) = anchor_best {
            for i in 0..seen_viable.len() {
                seen_viable[i] |= inside[i] && viable[i];
            }
        }
        if let Some(i) = anchor {
            seen_viable[i] = true;
        }
        if options.passes == TrimmingPasses::Reduced
            && (0..samples.nrows()).all(|i| !initial_inside[i] || !viable[i] || seen_viable[i])
        {
            break;
        }
    }
    match measure_regions(
        &best.candidate_regions,
        &options.measure,
        &options.geometry_work,
    ) {
        Ok(values) => {
            best.measure = Some(
                sample_statistics(
                    &best.is_inside,
                    viable.view(),
                    useful,
                    exclude.view(),
                    &values,
                )
                .map_err(region_error)?
                .weighted_measure,
            )
        }
        Err(error @ RegionError::CallbackFailure { .. }) => return Err(region_error(error)),
        Err(RegionError::InvalidInput(message)) => {
            return Err(DesignOptError::InvalidInput(message));
        }
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            best.measure = None;
            note_unavailable(&mut best, status);
        }
    }
    best.viable_volume = Some(viable_box_volume(
        samples,
        &Array1::from_iter((0..samples.nrows()).map(|row| best.is_inside[row] && viable[row])),
    )?);
    best.timings = Some(timings);
    Ok(best)
}

/// Independently rejection-sample every component and combine local rows into complete designs.
/// Rejected local rows supply optional padding. Fresh box rows fill missing padding coordinates.
/// The proposal cap counts local membership rows and fresh local padding fillers.
/// Optional padding uses the largest prefix that fits the remaining proposal and batch caps.
/// Return no full rows if a limit prevents any component from producing rows; never expose unfilled coordinates.
pub fn sample_individual_feasible(
    regions: &[Region],
    layout: &ComponentLayout,
    count: usize,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
) -> Result<RegionSamplingResult> {
    validate_regions(regions, layout, None)?;
    let start = Instant::now();
    let minimum = count
        .checked_mul(regions.len())
        .ok_or_else(|| DesignOptError::InvalidInput("minimum sampling work overflowed".into()))?;
    let mut result = RegionSamplingResult {
        samples: Array2::zeros((0, layout.dimension)),
        padding_samples: Array2::zeros((0, layout.dimension)),
        requested: count,
        attempted_count: 0,
        batches: 0,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: options.retain_history.then(Vec::new),
        elapsed_seconds: 0.0,
    };
    if options.maximum_proposals.is_some_and(|cap| minimum > cap) {
        result.termination = RegionSamplingTermination::ProposalLimit;
        return Ok(result);
    }
    let mut local_samples = Vec::new();
    let mut local_padding = Vec::new();
    for region in regions {
        let local_options = RegionSamplingOptions {
            maximum_proposals: options
                .maximum_proposals
                .map(|cap| cap.saturating_sub(result.attempted_count)),
            maximum_batches: options
                .maximum_batches
                .map(|cap| cap.saturating_sub(result.batches)),
            ..options.clone()
        };
        let local = match sample_region(region, count, rng, &local_options) {
            // Rejection sampling now raises this error. This keeps the work-limit stop of the workflow.
            Err(RegionError::GeometryUnavailable {
                status: GeometryStatus::WorkLimit,
                message,
            }) if message.starts_with("rejection sampling") => {
                result.termination = if message.contains("proposal limit") {
                    RegionSamplingTermination::ProposalLimit
                } else {
                    RegionSamplingTermination::BatchLimit
                };
                break;
            }
            other => other.map_err(region_error)?,
        };
        result.attempted_count += local.attempted_count;
        result.batches += local.batches;
        if local.termination != RegionSamplingTermination::Complete {
            result.termination = local.termination;
        }
        local_samples.push(local.samples);
        local_padding.push(local.padding_samples);
        if result.termination != RegionSamplingTermination::Complete {
            break;
        }
    }
    if result.termination == RegionSamplingTermination::Complete && options.maximum_padding > 0 {
        let mut low = 0usize;
        let mut high = local_padding
            .iter()
            .map(|points| points.nrows())
            .max()
            .unwrap_or(0)
            .min(options.maximum_padding);
        // Padding is optional. Choose the largest prefix whose fresh local fillers fit all caps.
        while low < high {
            let trial = low + (high - low).div_ceil(2);
            let missing: Vec<usize> = local_padding
                .iter()
                .map(|points| trial.saturating_sub(points.nrows()))
                .collect();
            let total = missing
                .iter()
                .try_fold(0usize, |sum, &value| sum.checked_add(value));
            let extra_batches = missing.iter().filter(|&&value| value > 0).count();
            let work_ok = total.is_some_and(|extra| {
                options
                    .maximum_proposals
                    .is_none_or(|cap| extra <= cap.saturating_sub(result.attempted_count))
            });
            let batch_ok = options
                .maximum_batches
                .is_none_or(|cap| extra_batches <= cap.saturating_sub(result.batches));
            if work_ok && batch_ok {
                low = trial;
            } else {
                high = trial - 1;
            }
        }
        result.padding_samples = Array2::zeros((low, layout.dimension));
        for (component, rejected) in local_padding.iter().enumerate() {
            let retained = rejected.nrows().min(low);
            let missing = low - retained;
            let filler = sample_box(regions[component].sampling_box(), missing, rng)?;
            result.attempted_count += missing;
            result.batches += usize::from(missing > 0);
            for (j, &column) in layout.indices[component].iter().enumerate() {
                for i in 0..retained {
                    result.padding_samples[[i, column]] = rejected[[i, j]];
                }
                for i in 0..missing {
                    result.padding_samples[[i + retained, column]] = filler[[i, j]];
                }
            }
        }
    }
    if local_samples.len() == regions.len() {
        let rows = local_samples
            .iter()
            .map(|points| points.nrows())
            .min()
            .unwrap_or(0);
        result.samples = Array2::zeros((rows, layout.dimension));
        for (component, points) in local_samples.iter().enumerate() {
            for (j, &column) in layout.indices[component].iter().enumerate() {
                for i in 0..rows {
                    result.samples[[i, column]] = points[[i, j]];
                }
            }
        }
    }
    if let Some(history) = &mut result.history {
        history.push(designopt_regions::RegionSamplingRecord {
            accepted: result.samples.nrows(),
            proposals: result.attempted_count,
            batches: result.batches,
        });
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// Full-design completion policy for unevaluated component shape evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ComponentShapeType {
    /// Share rows within inside/outside evidence groups and fill missing local coordinates uniformly from envelopes.
    Simple,
    /// Insert each component's boundary coordinates into independently feasible full-design complement rows.
    Advanced,
}

/// Assemble finite full-design shape rows from retained component boundary evidence.
///
/// Shape rows receive no model evaluations. Simple groups inside and outside shape evidence separately.
/// It uses the largest local row count per group and fills absent coordinates from proposal boxes.
/// Advanced draws feasible full designs, then inserts one component's boundary coordinates per block.
/// Its complements remain region-feasible; inserted outside evidence can make the full row outside.
/// Counts include uniform local fillers and feasible-complement proposals. Limits return incomplete output.
pub fn sample_component_shapes(
    regions: &[Region],
    layout: &ComponentLayout,
    shape_type: ComponentShapeType,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
) -> Result<RegionSamplingResult> {
    sample_component_shapes_with_sampler(regions, layout, shape_type, rng, options, &mut None)
}

/// Assemble shape rows with checked custom feasible complements. All counts include complement sampling.
/// Proposal and batch caps apply across every component block, not independently to each block.
pub fn sample_component_shapes_with_sampler(
    regions: &[Region],
    layout: &ComponentLayout,
    shape_type: ComponentShapeType,
    rng: &mut impl Rng,
    options: &RegionSamplingOptions,
    sampler: &mut Option<&mut dyn ComponentSampler>,
) -> Result<RegionSamplingResult> {
    validate_regions(regions, layout, None)?;
    let start = Instant::now();
    let groups = [
        shape_evidence(regions, Some(true))?,
        shape_evidence(regions, Some(false))?,
    ];
    let boundary = shape_evidence(regions, None)?;
    let requested = if shape_type == ComponentShapeType::Simple {
        groups
            .iter()
            .map(|group| group.iter().map(|points| points.nrows()).max().unwrap_or(0))
            .sum()
    } else {
        boundary.iter().map(|points| points.nrows()).sum()
    };
    let mut result = RegionSamplingResult {
        samples: Array2::zeros((0, layout.dimension)),
        padding_samples: Array2::zeros((0, layout.dimension)),
        requested,
        attempted_count: 0,
        batches: 0,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: None,
        elapsed_seconds: 0.0,
    };
    if shape_type == ComponentShapeType::Simple {
        let work: usize = groups
            .iter()
            .map(|group| {
                let count = group.iter().map(|points| points.nrows()).max().unwrap_or(0);
                group
                    .iter()
                    .map(|points| count - points.nrows())
                    .sum::<usize>()
            })
            .sum();
        let batches = groups
            .iter()
            .map(|group| {
                let count = group.iter().map(|points| points.nrows()).max().unwrap_or(0);
                group.iter().filter(|points| points.nrows() < count).count()
            })
            .sum();
        if options.maximum_proposals.is_some_and(|cap| work > cap) {
            result.termination = RegionSamplingTermination::ProposalLimit;
            return Ok(result);
        }
        if options.maximum_batches.is_some_and(|cap| batches > cap) {
            result.termination = RegionSamplingTermination::BatchLimit;
            return Ok(result);
        }
        for group in groups {
            let count = group.iter().map(|points| points.nrows()).max().unwrap_or(0);
            let mut rows = Array2::zeros((count, layout.dimension));
            for (component, points) in group.iter().enumerate() {
                let missing = count - points.nrows();
                let filler = sample_box(regions[component].sampling_box(), missing, rng)?;
                for (j, &column) in layout.indices[component].iter().enumerate() {
                    for i in 0..points.nrows() {
                        rows[[i, column]] = points[[i, j]];
                    }
                    for i in 0..missing {
                        rows[[i + points.nrows(), column]] = filler[[i, j]];
                    }
                }
            }
            result.samples = append_rows(&result.samples, rows.view())?;
        }
        result.attempted_count = work;
        result.batches = batches;
    } else if sampler.is_none()
        && options.maximum_proposals.is_none()
        && options.maximum_batches.is_none()
        && regions
            .iter()
            .all(|region| !matches!(region, Region::Dynamic(_)))
    {
        // Independent native complements can be drawn together. A component needs draws
        // only when at least one other component contributes shape rows.
        // Capped and custom sampling keeps its observable per-component call schedule.
        let nonempty = boundary.iter().filter(|points| points.nrows() > 0).count();
        let selected: Vec<usize> = boundary
            .iter()
            .enumerate()
            .filter(|(_, points)| nonempty > usize::from(points.nrows() > 0))
            .map(|(component, _)| component)
            .collect();
        result.samples = Array2::zeros((requested, layout.dimension));
        if !selected.is_empty() {
            let mut offset = 0usize;
            let mut local_indices = Vec::new();
            let mut full_columns = Vec::new();
            for &component in &selected {
                let width = layout.indices[component].len();
                local_indices.push((offset..offset + width).collect());
                full_columns.extend_from_slice(&layout.indices[component]);
                offset += width;
            }
            let local_layout = ComponentLayout::new(local_indices, offset)?;
            let local_regions: Vec<Region> = selected.iter().map(|&i| regions[i].clone()).collect();
            let controls = RegionSamplingOptions {
                maximum_padding: 0,
                ..options.clone()
            };
            let contexts = sample_individual_feasible(
                &local_regions,
                &local_layout,
                requested,
                rng,
                &controls,
            )?;
            result.attempted_count = contexts.attempted_count;
            result.batches = contexts.batches;
            result.direction_draws = contexts.direction_draws;
            result.termination = contexts.termination;
            if result.termination != RegionSamplingTermination::Complete {
                result.samples = Array2::zeros((0, layout.dimension));
                result.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(result);
            }
            for (local_column, &full_column) in full_columns.iter().enumerate() {
                result
                    .samples
                    .column_mut(full_column)
                    .assign(&contexts.samples.column(local_column));
            }
        }
        let mut offset = 0usize;
        for (component, points) in boundary.iter().enumerate() {
            for (local_column, &full_column) in layout.indices[component].iter().enumerate() {
                for row in 0..points.nrows() {
                    result.samples[[offset + row, full_column]] = points[[row, local_column]];
                }
            }
            offset += points.nrows();
        }
    } else {
        for (component, points) in boundary.iter().enumerate() {
            if points.nrows() == 0 {
                continue;
            }
            let controls = RegionSamplingOptions {
                maximum_padding: 0,
                maximum_proposals: options
                    .maximum_proposals
                    .map(|cap| cap.saturating_sub(result.attempted_count)),
                maximum_batches: options
                    .maximum_batches
                    .map(|cap| cap.saturating_sub(result.batches)),
                ..options.clone()
            };
            let mut complements = sample_components_checked(
                regions,
                layout,
                points.nrows(),
                rng,
                &controls,
                sampler,
            )?;
            result.attempted_count += complements.attempted_count;
            result.batches += complements.batches;
            if complements.termination != RegionSamplingTermination::Complete {
                result.termination = complements.termination;
                result.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(result);
            }
            for (j, &column) in layout.indices[component].iter().enumerate() {
                for i in 0..points.nrows() {
                    complements.samples[[i, column]] = points[[i, j]];
                }
            }
            result.samples = append_rows(&result.samples, complements.samples.view())?;
        }
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// Aligned trimming evidence. Synthetic shape/padding rows remain separate from evaluated model evidence.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentTrimData {
    /// Finite full-design rows, including any reused or synthetic rows.
    pub samples: Array2<f64>,
    /// Requirement acceptability labels. Synthetic rows use true without claiming model evaluation.
    pub acceptable: Array1<bool>,
    /// Usefulness labels. Padding uses false; shape usefulness follows its explicit phase policy.
    pub useful: Array1<bool>,
    /// Aligned ranking scores. Shape rows use zero; padding rows use -1.
    pub score: Array1<f64>,
    /// True for synthetic shape or padding rows. They never protect leanness or request leanness removal.
    pub is_auxiliary: Array1<bool>,
}

/// Result of removing unsupported geometry while protecting every initially retained evaluated viable row.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentLeannessResult {
    /// Valid selected native regions, each obtained from actual checked geometric cuts or refits.
    pub candidate_regions: Vec<Region>,
    /// Actual final full-product membership for the supplied evidence rows.
    pub is_inside: Array1<bool>,
    /// Initially retained evaluated acceptable/useful rows protected by every applied cut.
    pub protected_rows: usize,
    /// Non-useful evaluated rows still inside the final product.
    pub residual_removals: usize,
    /// Actual individual and combined trial-region constructions.
    pub candidates_evaluated: usize,
    /// Number of accepted defining cuts, including descriptions later made redundant by another cut.
    pub cuts_applied: usize,
    /// True when every requested target/component pass completed within reliable geometry and work limits.
    pub search_complete: bool,
    /// Ordinary completion, work limit, or unavailable geometry.
    pub status: ComponentTrimStatus,
    /// First unavailable geometric calculation, if any.
    pub geometry_status: Option<GeometryStatus>,
    /// Product of final component measures. None means this measure was unavailable.
    pub measure: Option<f64>,
    /// Optional applied-cut history. These records protect evaluated rows only.
    pub diagnostics: Option<Vec<ComponentCutRecord>>,
    /// Complete leanness duration in seconds.
    pub elapsed_seconds: f64,
}

/// Remove non-useful evaluated rows with source component leanness semantics.
///
/// Protect every evaluated acceptable/useful row that initially belongs to every component.
/// Auxiliary shape/padding rows are neither protected nor requested for removal.
/// Offer non-useful targets in stable ascending score order to every component.
/// Check all individual safe cuts, then try their combined concrete geometry.
/// If the combination loses a protected row, retains the target, or is unavailable, use the first safe trial.
/// The guarantee concerns supplied protected rows. It does not certify unsampled performance.
pub fn make_components_lean(
    regions: &[Region],
    layout: &ComponentLayout,
    data: &ComponentTrimData,
    options: &ComponentTrimmingOptions,
) -> Result<ComponentLeannessResult> {
    make_components_lean_with_ordering(
        regions,
        layout,
        data,
        options,
        &mut ChaCha8Rng::seed_from_u64(0),
        None,
    )
}

/// Remove unsupported evaluated evidence with a checked custom low-to-high exclusion order.
/// Use the first returned complete local permutation. Empty custom orders request no removals.
/// The default order does not consume the supplied generator. All containment and protected-row contracts remain unchanged.
pub fn make_components_lean_with_ordering(
    regions: &[Region],
    layout: &ComponentLayout,
    data: &ComponentTrimData,
    options: &ComponentTrimmingOptions,
    rng: &mut impl Rng,
    ordering: Option<&mut dyn BoxOrdering>,
) -> Result<ComponentLeannessResult> {
    validate_regions(regions, layout, None)?;
    validate_trim_data(data, layout.dimension)?;
    options.planar.validate().map_err(region_error)?;
    options.corner.validate().map_err(region_error)?;
    let start = Instant::now();
    let mut current = regions.to_vec();
    let mut membership =
        component_membership(&current, layout, data.samples.view()).map_err(region_error)?;
    let initial_inside = intersect_membership(&membership, data.samples.nrows());
    let protected = Array1::from_shape_fn(data.samples.nrows(), |i| {
        initial_inside[i] && data.acceptable[i] && data.useful[i] && !data.is_auxiliary[i]
    });
    let remove = Array1::from_shape_fn(data.samples.nrows(), |i| {
        !data.useful[i] && !data.is_auxiliary[i]
    });
    let order = trimming_order_with(
        remove.view(),
        data.score.view(),
        TrimmingOrderMode::ScoreAscending,
        rng,
        ordering,
    )?
    .into_iter()
    .next()
    .unwrap_or_default();
    let mut result = ComponentLeannessResult {
        candidate_regions: current.clone(),
        is_inside: initial_inside,
        protected_rows: protected.iter().filter(|v| **v).count(),
        residual_removals: 0,
        candidates_evaluated: 0,
        cuts_applied: 0,
        search_complete: true,
        status: ComponentTrimStatus::Complete,
        geometry_status: None,
        measure: None,
        diagnostics: options.retain_diagnostics.then(Vec::new),
        elapsed_seconds: 0.0,
    };
    'targets: for target in order {
        if !result.is_inside[target] || !protected.iter().any(|value| *value) {
            continue;
        }
        for component in 0..current.len() {
            if !membership[component][target] {
                continue;
            }
            let local_all = data.samples.select(Axis(1), &layout.indices[component]);
            let indices: Vec<usize> = (0..data.samples.nrows())
                .filter(|&i| membership[component][i])
                .collect();
            let position = indices.iter().position(|&i| i == target).ok_or_else(|| {
                DesignOptError::Numerical("leanness target lost local alignment".into())
            })?;
            let local = local_all.select(Axis(0), &indices);
            let keep = protected.select(Axis(0), &indices);
            let proposals = match current[component].propose_trimming(
                local.view(),
                position,
                keep.view(),
                &options.planar,
                &options.corner,
                &options.geometry_work,
            ) {
                Ok(value) => value,
                Err(error @ RegionError::CallbackFailure { .. }) => {
                    return Err(region_error(error));
                }
                Err(RegionError::InvalidInput(message)) => {
                    return Err(DesignOptError::InvalidInput(message));
                }
                Err(RegionError::GeometryUnavailable { status, .. }) => {
                    note_leanness_unavailable(&mut result, status);
                    continue;
                }
            };
            let mut safe: Vec<SafeLeannessCut> = Vec::new();
            for proposal in proposals {
                if !proposal.removal[position] {
                    continue;
                }
                if options
                    .maximum_candidates
                    .is_some_and(|cap| result.candidates_evaluated >= cap)
                {
                    note_leanness_unavailable(&mut result, GeometryStatus::WorkLimit);
                    break 'targets;
                }
                result.candidates_evaluated += 1;
                let mut retained = membership[component].clone();
                for (i, &global) in indices.iter().enumerate() {
                    retained[global] &= !proposal.removal[i];
                }
                if !retained.iter().any(|value| *value) {
                    continue;
                }
                let trial = match current[component].apply_trimming_trial(
                    local_all.view(),
                    retained.view(),
                    &proposal.cut,
                    true,
                    &options.geometry_work,
                ) {
                    Ok(value) => value,
                    Err(error @ RegionError::CallbackFailure { .. }) => {
                        return Err(region_error(error));
                    }
                    Err(RegionError::InvalidInput(message)) => {
                        return Err(DesignOptError::InvalidInput(message));
                    }
                    Err(RegionError::GeometryUnavailable { status, .. }) => {
                        note_leanness_unavailable(&mut result, status);
                        continue;
                    }
                };
                let actual = trial
                    .classify(local_all.view())
                    .map_err(region_error)?
                    .is_inside;
                let removed =
                    Array1::from_shape_fn(actual.len(), |i| membership[component][i] && !actual[i]);
                if actual[target]
                    || (0..actual.len()).any(|i| protected[i] && removed[i])
                    || !removed.iter().any(|value| *value)
                {
                    continue;
                }
                safe.push(SafeLeannessCut {
                    cut: proposal.cut,
                    region: trial,
                    removed,
                });
            }
            if safe.is_empty() {
                continue;
            }
            let union = Array1::from_shape_fn(data.samples.nrows(), |i| {
                safe.iter().any(|proposal| proposal.removed[i])
            });
            let retained =
                Array1::from_shape_fn(union.len(), |i| membership[component][i] && !union[i]);
            let cuts: Vec<RegionCut> = safe.iter().map(|proposal| proposal.cut.clone()).collect();
            if options
                .maximum_candidates
                .is_some_and(|cap| result.candidates_evaluated >= cap)
            {
                note_leanness_unavailable(&mut result, GeometryStatus::WorkLimit);
                break 'targets;
            }
            result.candidates_evaluated += 1;
            let combined = current[component].apply_trimmings(
                local_all.view(),
                retained.view(),
                &cuts,
                &options.geometry_work,
            );
            let mut accepted = None;
            let mut applied = 1;
            match combined {
                Ok(value) => {
                    let actual = value
                        .classify(local_all.view())
                        .map_err(region_error)?
                        .is_inside;
                    if !actual[target] && !(0..actual.len()).any(|i| protected[i] && !actual[i]) {
                        accepted = Some(value);
                        applied = safe.len();
                    }
                }
                Err(error @ RegionError::CallbackFailure { .. }) => {
                    return Err(region_error(error));
                }
                Err(RegionError::InvalidInput(message)) => {
                    return Err(DesignOptError::InvalidInput(message));
                }
                // Combining safe descriptions is optional. The already verified first safe trial remains valid.
                Err(RegionError::GeometryUnavailable { .. }) => (),
            }
            // Native box invariant: combined retained rows belong to every safe trial and include every protected row.
            // Their tight box excludes the target. Mixed-label updates cannot extend it with prior evidence.
            // A successful combined box refit therefore validates above and retains its complete evidence.
            // If this contract changes, this fallback needs full box application before publication.
            if accepted.is_none() {
                for proposal in &safe {
                    let final_trial = if current[component].as_dynamic().is_some() {
                        if options
                            .maximum_candidates
                            .is_some_and(|cap| result.candidates_evaluated >= cap)
                        {
                            note_leanness_unavailable(&mut result, GeometryStatus::WorkLimit);
                            break 'targets;
                        }
                        result.candidates_evaluated += 1;
                        let labels = Array1::from_shape_fn(proposal.removed.len(), |i| {
                            membership[component][i] && !proposal.removed[i]
                        });
                        match current[component].apply_trimming_trial(
                            local_all.view(),
                            labels.view(),
                            &proposal.cut,
                            false,
                            &options.geometry_work,
                        ) {
                            Ok(value) => value,
                            Err(error @ RegionError::CallbackFailure { .. }) => {
                                return Err(region_error(error));
                            }
                            Err(RegionError::InvalidInput(message)) => {
                                return Err(DesignOptError::InvalidInput(message));
                            }
                            Err(RegionError::GeometryUnavailable { status, .. }) => {
                                note_leanness_unavailable(&mut result, status);
                                continue;
                            }
                        }
                    } else {
                        proposal.region.clone()
                    };
                    let labels = final_trial
                        .classify(local_all.view())
                        .map_err(region_error)?
                        .is_inside;
                    if !labels[target] && !(0..labels.len()).any(|i| protected[i] && !labels[i]) {
                        accepted = Some(final_trial);
                        break;
                    }
                }
            }
            let Some(accepted) = accepted else {
                continue;
            };
            let actual = accepted
                .classify(local_all.view())
                .map_err(region_error)?
                .is_inside;
            for i in 0..actual.len() {
                membership[component][i] &= actual[i];
            }
            current[component] = accepted;
            result.is_inside = intersect_membership(&membership, data.samples.nrows());
            result.cuts_applied += applied;
            if let Some(diagnostics) = &mut result.diagnostics {
                let (measure, status) =
                    match measure_regions(&current, &options.measure, &options.geometry_work) {
                        Ok(values) => (Some(product_measure(&values).map_err(region_error)?), None),
                        Err(error @ RegionError::CallbackFailure { .. }) => {
                            return Err(region_error(error));
                        }
                        Err(RegionError::InvalidInput(message)) => {
                            return Err(DesignOptError::InvalidInput(message));
                        }
                        Err(RegionError::GeometryUnavailable { status, .. }) => {
                            (None, Some(status))
                        }
                    };
                diagnostics.push(ComponentCutRecord {
                    component,
                    target,
                    anchor: None,
                    retained_viable: result.protected_rows,
                    residual_exclusions: (0..remove.len())
                        .filter(|&i| remove[i] && result.is_inside[i])
                        .count(),
                    viable_volume: Some(viable_box_volume(
                        data.samples.view(),
                        &Array1::from_shape_fn(data.samples.nrows(), |row| {
                            result.is_inside[row]
                                && data.acceptable[row]
                                && data.useful[row]
                                && !data.is_auxiliary[row]
                        }),
                    )?),
                    weighted_measure: measure,
                    measure_status: status,
                });
            }
        }
    }
    result.residual_removals = (0..remove.len())
        .filter(|&i| remove[i] && result.is_inside[i])
        .count();
    result.candidate_regions = current;
    match measure_regions(
        &result.candidate_regions,
        &options.measure,
        &options.geometry_work,
    )
    .and_then(|values| product_measure(&values))
    {
        Ok(value) => result.measure = Some(value),
        Err(error @ RegionError::CallbackFailure { .. }) => return Err(region_error(error)),
        Err(RegionError::InvalidInput(message)) => {
            return Err(DesignOptError::InvalidInput(message));
        }
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            note_leanness_unavailable(&mut result, status)
        }
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// A finite count schedule indexed by zero-based phase iteration. The last entry repeats.
#[derive(Debug, Clone, Serialize)]
pub enum ComponentCountSchedule {
    /// Use the same nonnegative count at every iteration.
    Fixed(usize),
    /// Use a nonempty sequence and repeat its final entry.
    Values(Vec<usize>),
}

impl ComponentCountSchedule {
    /// Return the count for a zero-based iteration. Empty sequences return an input error.
    pub fn value(&self, iteration: usize) -> Result<usize> {
        match self {
            Self::Fixed(value) => Ok(*value),
            Self::Values(values) if !values.is_empty() => {
                Ok(values[iteration.min(values.len() - 1)])
            }
            Self::Values(_) => Err(DesignOptError::InvalidInput(
                "count schedules must be nonempty".into(),
            )),
        }
    }

    /// Return the finite schedule length for validation; fixed schedules contain one entry.
    fn len(&self) -> usize {
        match self {
            Self::Fixed(_) => 1,
            Self::Values(values) => values.len(),
        }
    }
}

/// Select source phase decisions or the earlier explicit native alternative.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
pub enum ComponentPhasePolicy {
    /// Skip consolidation trimming at its purity threshold, even during fixed iterations.
    #[default]
    Source,
    /// Use stop_on_pure_consolidation; otherwise trim every suitable iteration.
    Native,
}

/// Select source measured-volume adaptation or the earlier native purity ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
pub enum ComponentGrowthPolicy {
    /// Clip purity, compute the selected built-in factor, clip the factor, then clip the rate.
    #[default]
    Source,
    /// Multiply by purity/target clipped to [0.5, 2], then clip the rate.
    PurityRatio,
}

/// Availability of a bounded geometry-convergence comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ComponentGeometryChangeStatus {
    /// The selected normalized set or corner-face comparison completed.
    Complete,
    /// A reconstruction, linear-program count, or simplex pivot cap prevented completion.
    WorkLimit,
    /// The requested representation could not establish the needed dimension.
    Degenerate,
    /// Arithmetic or an uncertified linear-program endpoint prevented completion.
    ArithmeticUnavailable,
    /// Reconstructed geometry failed its consistency checks.
    HullConsistency,
    /// An optional custom comparison has no provider or no supported proof.
    CapabilityUnavailable,
    /// Positive membership tolerance changes the accepted set beyond its nominal boundary description.
    MembershipTolerance,
}

/// Compact comparison evidence. Actual work remains available without dense solver histories.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentGeometryEvidence {
    /// Finite nonnegative normalized change, or None when unavailable.
    pub change: Option<f64>,
    /// True only for a completed selected comparison.
    pub complete: bool,
    /// Availability independently of sampled purity.
    pub status: ComponentGeometryChangeStatus,
    /// Exact box, convex Hausdorff, canonical corner-face, or explicit empty-set comparison.
    pub metric: designopt_regions::GeometryMetric,
    /// Number of planned convex-distance solves for the whole comparison.
    pub planned_linear_programs: usize,
    /// Actual solver calls, including an unsuccessful final call.
    pub linear_programs: usize,
    /// Actual completed simplex pivots.
    pub linear_program_iterations: usize,
    /// Reconstructed vertices/intersections and partition pieces examined.
    pub geometry_cells: usize,
    /// Feasibility and optimality tolerance of convex-distance solves.
    pub numerical_tolerance: Option<f64>,
    /// False for provider-defined comparisons. Zero native counts then indicate no native solver was invoked.
    pub native_work_applicable: bool,
    /// Provider-defined metric name, otherwise None.
    pub provider_metric: Option<String>,
    /// Provider-reported work. Missing counts remain unknown, never fabricated zeros.
    pub provider_work: Option<DynamicWorkEvidence>,
}

/// Compare matching-domain native regions under the default explicit geometry work policy.
/// Boxes use qualified normalized endpoints. Convex sets use real nearest-set linear programs.
/// Corners use canonical exposed faces. Numerical or work failures remain unavailable evidence, never false zero change.
pub fn component_geometry_change(
    prior: &Region,
    current: &Region,
) -> Result<ComponentGeometryEvidence> {
    component_geometry_change_with_policy(prior, current, &GeometryWorkPolicy::default())
}

/// Compare matching-domain native sets under the supplied reconstruction, solve-count, and pivot limits.
/// Return compact complete/unavailable evidence with actual work. Invalid domains or mixed corner/convex input return errors.
pub fn component_geometry_change_with_policy(
    prior: &Region,
    current: &Region,
    policy: &GeometryWorkPolicy,
) -> Result<ComponentGeometryEvidence> {
    let evidence = designopt_regions::geometry_change_evidence(prior, current, policy)
        .map_err(region_error)?;
    let status = match evidence.status {
        None => ComponentGeometryChangeStatus::Complete,
        Some(GeometryStatus::WorkLimit) => ComponentGeometryChangeStatus::WorkLimit,
        Some(GeometryStatus::Degenerate) => ComponentGeometryChangeStatus::Degenerate,
        Some(GeometryStatus::ArithmeticUnavailable) => {
            ComponentGeometryChangeStatus::ArithmeticUnavailable
        }
        Some(GeometryStatus::HullConsistency) => ComponentGeometryChangeStatus::HullConsistency,
        Some(GeometryStatus::CapabilityUnavailable) => {
            ComponentGeometryChangeStatus::CapabilityUnavailable
        }
        Some(GeometryStatus::MembershipTolerance) => {
            ComponentGeometryChangeStatus::MembershipTolerance
        }
    };
    Ok(ComponentGeometryEvidence {
        change: evidence.change,
        complete: evidence.complete,
        status,
        metric: evidence.metric,
        planned_linear_programs: evidence.planned_linear_programs,
        linear_programs: evidence.linear_programs,
        linear_program_iterations: evidence.linear_program_iterations,
        geometry_cells: evidence.geometry_cells,
        numerical_tolerance: evidence.numerical_tolerance,
        native_work_applicable: evidence.native_work_applicable,
        provider_metric: evidence.provider_metric,
        provider_work: evidence.provider_work,
    })
}

/// Native component solution-space optimization controls.
/// Fixed phase counts remain explicit. No continuous-feasibility certificate is inferred from sampled purity.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentSsoOptions {
    /// Source phase decisions by default. Native retains the earlier stop/trim alternative.
    pub phase_policy: ComponentPhasePolicy,
    /// Source measured-volume adaptation by default; PurityRatio is an explicit native alternative.
    pub growth_policy: ComponentGrowthPolicy,
    /// Optional repeat-last schedule overriding number_samples for both phases.
    pub sample_schedule: Option<ComponentCountSchedule>,
    /// Optional exploration schedule overriding the common sample schedule.
    pub exploration_samples: Option<ComponentCountSchedule>,
    /// Optional consolidation schedule overriding the common sample schedule.
    pub consolidation_samples: Option<ComponentCountSchedule>,
    /// Optional repeat-last minimum padding schedule, indexed separately within each phase.
    pub minimum_padding_schedule: Option<ComponentCountSchedule>,
    /// Optional repeat-last maximum padding schedule. None uses maximum_padding.
    pub maximum_padding_schedule: Option<ComponentCountSchedule>,
    /// Additional hard row cap for exploration. None disables it.
    pub maximum_exploration_evaluations: Option<usize>,
    /// Additional hard row cap for consolidation. None disables it.
    pub maximum_consolidation_evaluations: Option<usize>,
    /// Disable sampled exploration convergence when true. Source default true.
    pub fixed_exploration_iterations: bool,
    /// Disable sampled consolidation early stopping when true. Source default true.
    pub fixed_consolidation_iterations: bool,
    /// Retain exploration geometry comparisons under fixed iteration counts.
    pub save_geometry_change: bool,
    /// Accept suitable consolidation samples before trimming at this purity in `[0,1]`. Default 1.
    pub consolidation_purity: f64,
    /// Required sampled acceptability for exploration convergence. Default 0.95.
    pub exploration_purity: f64,
    /// Largest complete normalized geometry change for exploration convergence. Default 0.01.
    pub exploration_geometry_tolerance: f64,
    /// Keep the current rate at full purity before clipping. Source default true.
    pub do_not_adapt_on_full_purity: bool,
    /// Lower clipped purity for source adaptation. Default 0.001.
    pub minimum_purity_for_adaptation: f64,
    /// Upper clipped purity for source adaptation; must be below one. Default 0.999.
    pub maximum_purity_for_adaptation: f64,
    /// Lower multiplicative source growth factor. Default 0.2.
    pub minimum_growth_factor: f64,
    /// Upper multiplicative source growth factor. Default 1.5.
    pub maximum_growth_factor: f64,
    /// Source built-in volume, conservative volume, or linear multiplier. Default Volume.
    pub growth_adaptation: GrowthAdaptation,
    /// Remove unsupported non-useful evaluated rows after each complete trim and/or at the end. Default Always.
    pub apply_leanness: LeannessPolicy,
    /// Include generated padding as acceptable, non-useful auxiliary rows. Default true.
    pub use_padding: bool,
    /// Minimum full-design padding rows per iteration, supplemented uniformly from the combined proposal box.
    pub minimum_padding: usize,
    /// Maximum retained full-design padding rows. None keeps every available rejection row.
    pub maximum_padding: Option<usize>,
    /// Shape policy during exploration. None disables shape augmentation. Default Advanced.
    pub shape_exploration: Option<ComponentShapeType>,
    /// Shape policy during consolidation. None disables shape augmentation. Default Simple.
    pub shape_consolidation: Option<ComponentShapeType>,
    /// Permit exploration shape rows as intermediate viable anchors. They never protect leanness. Default false.
    pub shape_samples_useful_exploration: bool,
    /// Permit consolidation shape rows as intermediate viable anchors. They never protect leanness. Default false.
    pub shape_samples_useful_consolidation: bool,
    /// Accumulate evaluated consolidation rows/labels for later trimming without reevaluation. Default false.
    pub reuse_previous_samples: bool,
    /// Retain generated padding arrays in iteration records. Default false.
    pub retain_padding_samples: bool,
    /// Retain generated shape arrays in iteration records. Default false.
    pub retain_shape_samples: bool,
    /// Retain aligned current/reused/shape/padding trimming input arrays. Default false.
    pub retain_trimming_samples: bool,
    /// Performance/physical-feasibility label combination. Default Omega2.
    pub requirement_space: RequirementSpace,
    /// Built-in ranking policy for performance deficits. Labels still use the original deficit signs.
    pub performance_scoring: DeficitScoringPolicy,
    /// Built-in ranking policy for physical deficits. Labels still use the original deficit signs.
    pub physical_scoring: DeficitScoringPolicy,
    /// Optional finite positive performance weights, expanded against the evaluator requirement columns.
    pub performance_weights: Option<Array1<f64>>,
    /// Optional finite positive physical weights, expanded against the evaluator requirement columns.
    pub physical_weights: Option<Array1<f64>>,
    /// Positive full-design samples per iteration. Default 100.
    pub number_samples: usize,
    /// Optional total iteration allowance. None resolves to 40 when a phase limit is missing.
    pub maximum_iterations: Option<usize>,
    /// Explicit exploration iterations, each with growth. None allocates the missing count automatically.
    pub maximum_exploration_iterations: Option<usize>,
    /// Explicit consolidation iterations without growth. None allocates the missing count automatically.
    pub maximum_consolidation_iterations: Option<usize>,
    /// Whole-model-batch row cap. None disables it.
    pub maximum_function_evaluations: Option<usize>,
    /// Initial domain-scaled region growth fraction. Default 0.1.
    pub growth_rate: f64,
    /// Adapt the next exploration rate after each outcome using the selected growth policy.
    pub adaptive_growth: bool,
    /// Smallest source adapted rate. Default zero.
    pub minimum_growth_rate: f64,
    /// Largest source adapted rate. Default 0.2.
    pub maximum_growth_rate: f64,
    /// Purity target in (0,1]. Default 0.7.
    pub target_accepted_fraction: f64,
    /// Adaptive exploration samples below this acceptable fraction roll back. Default 0.15.
    pub minimum_purity_reset: f64,
    /// Native phase policy only: stop after a completely acceptable suitable consolidation sample.
    pub stop_on_pure_consolidation: bool,
    /// Component sampler controls. Each sampler call defaults to 1,000,000 local proposal/filler rows.
    pub sampling: RegionSamplingOptions,
    /// Complete greedy trimming search and geometry/measure work controls.
    pub trimming: ComponentTrimmingOptions,
    /// Retain iteration metrics. Default true.
    pub retain_iterations: bool,
    /// Retain sampled arrays in iteration records. Default false.
    pub retain_samples: bool,
    /// Retain model deficits and labels in iteration records. Default false.
    pub retain_evaluations: bool,
    /// Retain independent before/after region copies in iteration records. Default false.
    pub retain_regions: bool,
    /// Retain complete trimming results in iteration records. Default false; summary signals remain available.
    pub retain_trimming: bool,
}

impl Default for ComponentSsoOptions {
    /// Return full trimming defaults with explicit finite phase counts and sampler budget.
    fn default() -> Self {
        Self {
            phase_policy: ComponentPhasePolicy::Source,
            growth_policy: ComponentGrowthPolicy::Source,
            sample_schedule: None,
            exploration_samples: None,
            consolidation_samples: None,
            minimum_padding_schedule: None,
            maximum_padding_schedule: None,
            maximum_exploration_evaluations: None,
            maximum_consolidation_evaluations: None,
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            save_geometry_change: false,
            consolidation_purity: 1.0,
            exploration_purity: 0.95,
            exploration_geometry_tolerance: 0.01,
            do_not_adapt_on_full_purity: true,
            minimum_purity_for_adaptation: 0.001,
            maximum_purity_for_adaptation: 0.999,
            minimum_growth_factor: 0.2,
            maximum_growth_factor: 1.5,
            growth_adaptation: GrowthAdaptation::Volume,
            apply_leanness: LeannessPolicy::Always,
            use_padding: true,
            minimum_padding: 0,
            maximum_padding: None,
            shape_exploration: Some(ComponentShapeType::Advanced),
            shape_consolidation: Some(ComponentShapeType::Simple),
            shape_samples_useful_exploration: false,
            shape_samples_useful_consolidation: false,
            reuse_previous_samples: false,
            retain_padding_samples: false,
            retain_shape_samples: false,
            retain_trimming_samples: false,
            requirement_space: RequirementSpace::Omega2,
            performance_scoring: DeficitScoringPolicy::default(),
            physical_scoring: DeficitScoringPolicy::default(),
            performance_weights: None,
            physical_weights: None,
            number_samples: 100,
            maximum_iterations: None,
            maximum_exploration_iterations: None,
            maximum_consolidation_iterations: None,
            maximum_function_evaluations: None,
            growth_rate: 0.1,
            adaptive_growth: true,
            minimum_growth_rate: 0.0,
            maximum_growth_rate: 0.2,
            target_accepted_fraction: 0.7,
            minimum_purity_reset: 0.15,
            stop_on_pure_consolidation: true,
            sampling: RegionSamplingOptions {
                maximum_proposals: Some(1_000_000),
                ..RegionSamplingOptions::default()
            },
            trimming: ComponentTrimmingOptions::default(),
            retain_iterations: true,
            retain_samples: false,
            retain_evaluations: false,
            retain_regions: false,
            retain_trimming: false,
        }
    }
}

impl ComponentSsoOptions {
    /// Select the earlier native phase/growth alternative with its original numerical defaults.
    pub fn native() -> Self {
        Self {
            phase_policy: ComponentPhasePolicy::Native,
            growth_policy: ComponentGrowthPolicy::PurityRatio,
            maximum_exploration_iterations: Some(20),
            maximum_consolidation_iterations: Some(20),
            minimum_growth_rate: 0.001,
            maximum_growth_rate: 1.0,
            target_accepted_fraction: 1.0,
            minimum_purity_reset: 0.0,
            ..Self::default()
        }
    }

    /// Resolve a positive sample count for one zero-based phase iteration. Repeat the last schedule entry.
    pub fn sample_count(&self, phase: OptimizationPhase, iteration: usize) -> Result<usize> {
        let value = match self.phase_schedule(phase) {
            Some(schedule) => schedule.value(iteration)?,
            None => self.number_samples,
        };
        if value == 0 {
            return Err(DesignOptError::InvalidInput(
                "sample schedules must be positive".into(),
            ));
        }
        Ok(value)
    }

    /// Allocate nonnegative phase counts from explicit limits and the total iteration allowance.
    /// Two explicit limits take precedence. Otherwise use maximum_iterations or the default total of 40.
    /// Subtract one explicit phase with saturation, or split the total evenly when neither phase is explicit.
    /// Evaluation caps admit complete scheduled batches at runtime. They never allocate phase counts.
    pub fn phase_iterations(&self) -> Result<(usize, usize)> {
        self.validate()?;
        let (exploration, consolidation) = (
            self.maximum_exploration_iterations,
            self.maximum_consolidation_iterations,
        );
        if let (Some(first), Some(second)) = (exploration, consolidation) {
            return Ok((first, second));
        }
        let total = self.maximum_iterations.unwrap_or(40);
        Ok(match (exploration, consolidation) {
            (None, None) => (total / 2, total - total / 2),
            (Some(first), None) => (first, total.saturating_sub(first)),
            (None, Some(second)) => (total.saturating_sub(second), second),
            _ => unreachable!(),
        })
    }

    /// Select the phase override, then the common schedule. None uses the fixed number_samples count.
    fn phase_schedule(&self, phase: OptimizationPhase) -> Option<&ComponentCountSchedule> {
        (if phase == OptimizationPhase::Exploration {
            &self.exploration_samples
        } else {
            &self.consolidation_samples
        })
        .as_ref()
        .or(self.sample_schedule.as_ref())
    }

    /// Resolve nonnegative minimum and optional maximum padding for a zero-based phase iteration.
    pub fn padding_limits(&self, iteration: usize) -> Result<(usize, Option<usize>)> {
        let minimum = match &self.minimum_padding_schedule {
            Some(schedule) => schedule.value(iteration)?,
            None => self.minimum_padding,
        };
        let maximum = match &self.maximum_padding_schedule {
            Some(schedule) => Some(schedule.value(iteration)?),
            None => self.maximum_padding,
        };
        if maximum.is_some_and(|maximum| minimum > maximum) {
            return Err(DesignOptError::InvalidInput(
                "minimum padding must not exceed maximum padding".into(),
            ));
        }
        Ok((minimum, maximum))
    }

    /// Validate positive sample/batch sizes, finite ordered growth bounds, and purity fractions.
    pub fn validate(&self) -> Result<()> {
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
        self.trimming.planar.validate().map_err(region_error)?;
        self.trimming.corner.validate().map_err(region_error)?;
        for schedule in [
            &self.sample_schedule,
            &self.exploration_samples,
            &self.consolidation_samples,
        ]
        .into_iter()
        .flatten()
        {
            if schedule.len() == 0
                || (0..schedule.len())
                    .any(|index| !matches!(schedule.value(index), Ok(value) if value > 0))
            {
                return Err(DesignOptError::InvalidInput(
                    "sample schedules must be nonempty and positive".into(),
                ));
            }
        }
        let padding_entries = [
            &self.minimum_padding_schedule,
            &self.maximum_padding_schedule,
        ]
        .into_iter()
        .flatten()
        .map(ComponentCountSchedule::len)
        .max()
        .unwrap_or(1);
        if padding_entries == 0 {
            return Err(DesignOptError::InvalidInput(
                "padding schedules must be nonempty".into(),
            ));
        }
        for iteration in 0..padding_entries {
            self.padding_limits(iteration)?;
        }
        if [
            self.consolidation_purity,
            self.exploration_purity,
            self.minimum_purity_for_adaptation,
            self.maximum_purity_for_adaptation,
        ]
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
            || self.minimum_purity_for_adaptation > self.maximum_purity_for_adaptation
            || (self.adaptive_growth && self.maximum_purity_for_adaptation >= 1.0)
            || !self.minimum_growth_factor.is_finite()
            || self.minimum_growth_factor < 0.0
            || !self.maximum_growth_factor.is_finite()
            || self.maximum_growth_factor < self.minimum_growth_factor
            || !self.exploration_geometry_tolerance.is_finite()
            || self.exploration_geometry_tolerance < 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "component convergence or adaptation controls are invalid".into(),
            ));
        }
        if self.number_samples == 0
            || self.sampling.batch_size == Some(0)
            || !self.growth_rate.is_finite()
            || self.growth_rate < 0.0
            || !self.minimum_growth_rate.is_finite()
            || self.minimum_growth_rate < 0.0
            || !self.maximum_growth_rate.is_finite()
            || self.maximum_growth_rate < self.minimum_growth_rate
            || !self.target_accepted_fraction.is_finite()
            || self.target_accepted_fraction <= 0.0
            || self.target_accepted_fraction > 1.0
            || !self.minimum_purity_reset.is_finite()
            || !(0.0..=1.0).contains(&self.minimum_purity_reset)
            || self.trimming.maximum_passes == Some(0)
            || self.trimming.measure.number_samples == Some(0)
        {
            return Err(DesignOptError::InvalidInput(
                "component SSO sample counts, growth bounds, or purity controls are invalid".into(),
            ));
        }
        Ok(())
    }
}

/// Logical run termination. Geometry availability and sampled convergence remain distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComponentTerminationReason {
    /// No evaluator batch completed.
    NotRun,
    /// No useful accepted evaluated witness remains, or consolidation was invalid.
    NoValidSample,
    /// The last consolidation batch met its purity target.
    ConsolidationComplete,
    /// Exploration converged without a configured consolidation phase.
    ExplorationConverged,
    /// A model, sampler, trimming, or geometry work cap stopped requested work.
    WorkLimit,
    /// Required geometry was unavailable.
    GeometryUnavailable,
    /// The last attempted nonfixed exploration convergence comparison was unavailable.
    GeometryIncomplete,
    /// The total evaluator row cap was reached or refused a batch.
    EvaluationLimit,
    /// The consolidation evaluator cap was reached or refused a batch.
    ConsolidationEvaluationLimit,
    /// The exploration-only evaluator cap was reached or refused a batch.
    ExplorationEvaluationLimit,
    /// No higher-priority stopping fact applies.
    IterationLimit,
    /// A native progress callback stopped the run.
    Stopped,
}

/// Measured stage durations in seconds for one completed iteration.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ComponentIterationTimings {
    /// Source growth adaptation duration.
    pub adapt_growth: f64,
    /// Complete geometry/purity convergence check duration.
    pub convergence: f64,
    /// Shape completion and trimming-evidence preparation duration.
    pub prepare: f64,
    /// Per-iteration leanness duration.
    pub leanness: f64,
    /// Region growth duration.
    pub grow: f64,
    /// Candidate-region sampling duration.
    pub sample: f64,
    /// Model evaluator duration.
    pub evaluate: f64,
    /// Label construction duration.
    pub label: f64,
    /// Component trimming duration.
    pub trim: f64,
    /// Complete iteration duration, including region measures.
    pub total: f64,
}

/// Completed iteration evidence with independently optional retained arrays.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentIterationRecord {
    /// Native cut-search durations, retained even when full trimming history is disabled.
    /// None means no trim ran or a whole-trimmer callback did not expose internal durations.
    /// Per-iteration leanness has its own clock and is excluded from these durations.
    pub trimming_timings: Option<TrimmingTimings>,
    /// Native strategy work and optional external facts. None when ordinary built-in dispatch ran.
    pub trimming_strategy_work: Option<crate::component_strategies::ComponentStrategyWork>,
    /// Whether this iteration satisfied the active phase's configured sampled stopping criterion.
    pub phase_converged: bool,
    /// Per-component complete/unavailable comparisons. Empty when no exploration check was requested.
    pub geometry_evidence: Vec<ComponentGeometryEvidence>,
    /// Full-design padding rows generated without model evaluation.
    pub generated_padding: usize,
    /// Padding rows included in this iteration's trimming evidence.
    pub used_padding: usize,
    /// Constructed full-design shape rows included without model evaluation.
    pub shape_samples_count: usize,
    /// Earlier evaluated consolidation rows included without reevaluation.
    pub reused_samples: usize,
    /// Optional generated padding designs, including rows unused by an unsuitable iteration.
    pub padding_samples: Option<Array2<f64>>,
    /// Optional generated full-design shape rows. None when shape preparation did not run or retention is disabled.
    pub shape_samples: Option<Array2<f64>>,
    /// Optional aligned trimming input, including source labels and auxiliary masks.
    pub trimming_data: Option<ComponentTrimData>,
    /// Per-iteration leanness completion, independent of full-result retention.
    pub leanness_search_complete: Option<bool>,
    /// Per-iteration leanness candidate count.
    pub leanness_candidates: usize,
    /// Per-iteration leanness accepted cut count.
    pub leanness_cuts: usize,
    /// Optional complete per-iteration leanness result, controlled by retain_trimming.
    pub leanness: Option<ComponentLeannessResult>,
    /// One-based phase iteration number.
    pub iteration: usize,
    /// Exploration grows regions; consolidation leaves their pre-trim geometry unchanged.
    pub phase: OptimizationPhase,
    /// Actual full-design model rows evaluated.
    pub number_samples: usize,
    /// Actual acceptable row count.
    pub number_acceptable: usize,
    /// Actual useful row count.
    pub number_useful: usize,
    /// Actual jointly acceptable/useful row count.
    pub number_joint: usize,
    /// Acceptable row count divided by sample count.
    pub purity: f64,
    /// Domain-scaled growth rate, or None for consolidation.
    pub growth_rate: Option<f64>,
    /// Next exploration-rate decision; None during consolidation.
    pub growth_rate_update: Option<GrowthRateUpdate>,
    /// Reduced next rate after rollback, otherwise None.
    pub growth_rate_after_rollback: Option<f64>,
    /// True when insufficient sampled evidence kept the prior accepted regions.
    pub rolled_back: bool,
    /// Per-component pre-trim exact/estimated measures, including estimation uncertainty.
    pub measures_before: Vec<MeasureEstimate>,
    /// Per-component accepted post-trim measures.
    pub measures_after: Vec<MeasureEstimate>,
    /// Optional independent pre-trim regions.
    pub regions_before: Option<Vec<Region>>,
    /// Optional independent accepted post-trim regions.
    pub regions_after: Option<Vec<Region>>,
    /// Optional sampled full-design rows.
    pub samples: Option<Array2<f64>>,
    /// Optional model deficit arrays.
    pub evaluation: Option<DesignEvaluation>,
    /// Optional row labels and scores.
    pub labels: Option<DesignLabels>,
    /// Optional actual trimming outcome. None for rollback or threshold-accepted consolidation.
    pub trimming: Option<ComponentTrimResult>,
    /// Summary trimming status, independent of full trimming-result retention.
    pub trimming_status: Option<ComponentTrimStatus>,
    /// Whether the configured trim search completed. None when trimming did not run.
    pub trimming_search_complete: Option<bool>,
    /// Rejected sample rows remaining inside after the attempted trim. None when trimming did not run.
    pub residual_exclusions: Option<usize>,
    /// Actual complete order/anchor passes of this iteration.
    pub trimming_passes: usize,
    /// Actual trial and selected full-region constructions attempted by this iteration.
    pub trimming_candidates: usize,
    /// Local proposal/filler rows plus full-design minimum-padding supplements used during this iteration.
    pub sampler_proposals: usize,
    /// Measured stage durations.
    pub timings: ComponentIterationTimings,
}

/// Selected native component regions and all requested run evidence.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentOptimizationResult {
    /// Every custom strategy invocation, including interrupted validation, independent of history retention.
    pub trimming_strategy_work: Vec<crate::component_strategies::ComponentStrategyWork>,
    /// Completion signal of final leanness after any ordinary run termination, when configured and evidence exists.
    pub final_leanness_status: Option<ComponentTrimStatus>,
    /// Optional complete final leanness result, controlled by retain_trimming.
    pub final_leanness: Option<ComponentLeannessResult>,
    /// Actual convex geometry-comparison solver calls, independent of retained iterations.
    pub geometry_linear_programs: usize,
    /// One provider-work observation per custom geometry comparison, independent of history retention.
    /// None records a provider comparison without work evidence. Its missing counters remain unknown.
    pub provider_geometry_work: Vec<Option<DynamicWorkEvidence>>,
    /// Actual completed geometry-comparison simplex pivots.
    pub geometry_linear_program_iterations: usize,
    /// Actual reconstructed comparison vertices/intersections and partition pieces examined.
    pub geometry_cells: usize,
    /// Actual individual/combined leanness trials across iteration and final passes.
    pub leanness_candidates: usize,
    /// Accepted leanness cut descriptions across iteration and final passes.
    pub leanness_cuts: usize,
    /// Initial regions copied before growth.
    pub initial_regions: Vec<Region>,
    /// Outer full-design domain.
    pub design_space: DesignBox,
    /// Ordered complete coordinate partition.
    pub component_layout: ComponentLayout,
    /// Last accepted concrete region product.
    pub candidate_regions: Vec<Region>,
    /// Effective run controls.
    pub options: ComponentSsoOptions,
    /// Optional retained completed iteration records.
    pub iterations: Vec<ComponentIterationRecord>,
    /// Actual completed model iterations, independent of retention.
    pub n_iterations: usize,
    /// Actual full-design evaluator rows, including unsuitable samples.
    pub evaluated_rows: usize,
    /// Actual evaluator calls.
    pub evaluation_batches: usize,
    /// Actual local proposal/filler rows and minimum-padding supplements, including interrupted sampling work.
    pub sampler_proposals: usize,
    /// Run stop reason. No value certifies unsampled feasibility.
    pub termination_reason: ComponentTerminationReason,
    /// All applicable stopping facts in priority order.
    pub termination_reasons: Vec<ComponentTerminationReason>,
    /// A useful accepted evaluated row remains inside every returned region.
    pub has_useful_retained_evidence: bool,
    /// Retained unavailable geometry status, including incomplete searches that allowed later iterations.
    pub geometry_status: Option<GeometryStatus>,
    /// Product of defined final component measures. None means geometry or its measure remains unavailable.
    pub final_measure: Option<f64>,
    /// Per-component final measure estimates and uncertainty. Empty when initial measurement was unavailable.
    pub final_component_measures: Vec<MeasureEstimate>,
    /// Complete run elapsed seconds.
    pub elapsed_seconds: f64,
    /// Explicit generator seed/algorithm for the seeded entry point, otherwise None.
    pub random_provenance: Option<RandomProvenance>,
}

/// Replace full-design candidate sampling while keeping row alignment, membership, and bounded work explicit.
pub trait ComponentSampler {
    /// Return finite full-design rows and optional padding under the supplied proposal and batch caps.
    /// Complete output has exactly `count` product-member rows. Limited output may contain a shorter valid prefix.
    fn sample(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        count: usize,
        rng: &mut dyn RngCore,
        controls: &RegionSamplingOptions,
    ) -> Result<RegionSamplingResult>;
}

impl<F> ComponentSampler for F
where
    F: FnMut(
        &[Region],
        &ComponentLayout,
        usize,
        &mut dyn RngCore,
        &RegionSamplingOptions,
    ) -> Result<RegionSamplingResult>,
{
    /// Invoke the mutable sampling closure with the active product and local work controls.
    fn sample(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        count: usize,
        rng: &mut dyn RngCore,
        controls: &RegionSamplingOptions,
    ) -> Result<RegionSamplingResult> {
        self(regions, layout, count, rng, controls)
    }
}

/// Checked candidate-complement sampling available to custom boundary-shape strategies.
pub struct ComponentShapeControls<'a> {
    /// Applicable proposal and batch caps. Boundary shape output never includes padding.
    pub sampling: &'a RegionSamplingOptions,
    sampler: &'a mut Option<&'a mut dyn ComponentSampler>,
}

impl ComponentShapeControls<'_> {
    /// Draw `count` full product-member rows through the selected candidate sampler, with no padding.
    /// This applies the mandatory minimum-work precheck and validates every returned row and count.
    pub fn sample_complements(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        count: usize,
        rng: &mut dyn RngCore,
    ) -> Result<RegionSamplingResult> {
        let controls = RegionSamplingOptions {
            maximum_padding: 0,
            ..self.sampling.clone()
        };
        let mut borrowed_rng = rng;
        sample_components_checked(
            regions,
            layout,
            count,
            &mut borrowed_rng,
            &controls,
            self.sampler,
        )
    }
}

/// Replace unevaluated boundary-shape construction. Inserted shape rows need not belong to the current region.
pub trait ComponentShapeSampler {
    /// Return finite full-design rows inside the combined proposal box, with no padding and explicit work counts.
    /// Use `controls.sample_complements` when feasible complement coordinates are needed.
    fn sample(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        shape_type: ComponentShapeType,
        rng: &mut dyn RngCore,
        controls: &mut ComponentShapeControls<'_>,
    ) -> Result<RegionSamplingResult>;
}

impl<F> ComponentShapeSampler for F
where
    F: FnMut(
        &[Region],
        &ComponentLayout,
        ComponentShapeType,
        &mut dyn RngCore,
        &mut ComponentShapeControls<'_>,
    ) -> Result<RegionSamplingResult>,
{
    /// Invoke the boundary-shape closure with checked candidate-complement controls.
    fn sample(
        &mut self,
        regions: &[Region],
        layout: &ComponentLayout,
        shape_type: ComponentShapeType,
        rng: &mut dyn RngCore,
        controls: &mut ComponentShapeControls<'_>,
    ) -> Result<RegionSamplingResult> {
        self(regions, layout, shape_type, rng, controls)
    }
}

/// Optional mutable native strategies. Missing callbacks preserve the documented complete built-in searches.
#[derive(Default)]
pub struct ComponentSsoCallbacks<'a> {
    /// Independent whole-trimmer and cut/component/pass rankings, with counted mandatory validation.
    pub trimming: crate::component_strategies::ComponentTrimmingStrategies<'a>,
    /// Observe each completed iteration independently of history retention.
    pub progress: Option<&'a mut ComponentProgress<'a>>,
    /// Replace candidate sampling. The coordinator checks actual product membership and returned work counts.
    pub sampler: Option<&'a mut dyn ComponentSampler>,
    /// Replace fresh padding from the combined proposal box. Output must contain the exact requested finite rows.
    pub padding_sampler: Option<&'a mut dyn BoxSampler>,
    /// Replace full-design boundary shapes. The coordinator checks proposal-box membership and excludes padding.
    pub shape_sampler: Option<&'a mut dyn ComponentShapeSampler>,
    /// Replace the source growth multiplier. The configured purity, multiplier, and growth bounds still apply.
    pub growth_adaptation: Option<&'a mut BoxGrowthAdaptation<'a>>,
    /// Replace performance and physical good/bad ranking functions independently. Labels remain deficit-based.
    pub scorers: LabelScorers<'a>,
    /// Replace complete local exclusion permutations in the greedy trimmer.
    pub ordering: Option<&'a mut dyn BoxOrdering>,
}

/// Validate callback result arrays and applicable caps before any evaluator call.
fn validate_component_sample(
    result: &RegionSamplingResult,
    layout: &ComponentLayout,
    controls: &RegionSamplingOptions,
) -> Result<()> {
    validate_samples(result.samples.view(), layout.dimension)?;
    validate_samples(result.padding_samples.view(), layout.dimension)?;
    if !result.elapsed_seconds.is_finite()
        || result.elapsed_seconds < 0.0
        || result.samples.nrows() > result.requested
        || (result.termination == RegionSamplingTermination::Complete
            && result.samples.nrows() != result.requested)
        || result.padding_samples.nrows() > controls.maximum_padding
        || controls
            .maximum_proposals
            .is_some_and(|cap| result.attempted_count > cap)
        || controls
            .maximum_batches
            .is_some_and(|cap| result.batches > cap)
    {
        return Err(DesignOptError::InvalidInput(
            "component sampler output violates counts, duration, or work caps".into(),
        ));
    }
    Ok(())
}

/// Apply mandatory preflight work checks, call the selected candidate sampler, and verify its actual geometry labels.
fn sample_components_checked(
    regions: &[Region],
    layout: &ComponentLayout,
    count: usize,
    rng: &mut impl Rng,
    controls: &RegionSamplingOptions,
    sampler: &mut Option<&mut dyn ComponentSampler>,
) -> Result<RegionSamplingResult> {
    let minimum = count
        .checked_mul(regions.len())
        .ok_or_else(|| DesignOptError::InvalidInput("minimum sampling work overflowed".into()))?;
    if controls.maximum_proposals.is_some_and(|cap| minimum > cap) {
        return Ok(RegionSamplingResult {
            samples: Array2::zeros((0, layout.dimension)),
            padding_samples: Array2::zeros((0, layout.dimension)),
            requested: count,
            attempted_count: 0,
            batches: 0,
            direction_draws: 0,
            termination: RegionSamplingTermination::ProposalLimit,
            history: None,
            elapsed_seconds: 0.0,
        });
    }
    let native_membership_checked = sampler.is_none()
        && regions
            .iter()
            .all(|region| !matches!(region, Region::Dynamic(_)));
    let result = if let Some(sampler) = sampler.as_mut() {
        sampler.sample(regions, layout, count, rng, controls)?
    } else {
        sample_individual_feasible(regions, layout, count, rng, controls)?
    };
    validate_component_sample(&result, layout, controls)?;
    if result.requested != count {
        return Err(DesignOptError::InvalidInput(
            "candidate sampler requested count must match its input".into(),
        ));
    }
    for (component, region) in regions.iter().enumerate() {
        let local = result.samples.select(Axis(1), &layout.indices[component]);
        if region
            .bounds()
            .contains(local.view())?
            .iter()
            .any(|inside| !inside)
        {
            return Err(DesignOptError::InvalidInput(
                "candidate sampler returned a design outside its declared component domain".into(),
            ));
        }
    }
    if (!native_membership_checked
        && intersect_membership(
            &component_membership(regions, layout, result.samples.view()).map_err(region_error)?,
            result.samples.nrows(),
        )
        .iter()
        .any(|inside| !inside))
        || combined_sampling_box(regions, layout)?
            .contains(result.padding_samples.view())?
            .iter()
            .any(|inside| !inside)
    {
        return Err(DesignOptError::InvalidInput(
            "candidate sampler returned an outside design or padding outside its proposal box"
                .into(),
        ));
    }
    Ok(result)
}

/// Observe one completed iteration. Return true to stop normally after retaining its accepted geometry.
pub type ComponentProgress<'a> = dyn FnMut(&ComponentIterationRecord) -> bool + 'a;

/// Optimize a Cartesian product of native regions using a caller-owned random generator.
/// Inputs require complete ordered layout, matching positive-width region domains, and a mutable evaluator.
/// Return the last accepted regions, ordinary termination signals, work counts, and requested diagnostics.
/// Exploration grows before sampling. Consolidation samples without growth and can accept its purity threshold before trimming.
pub fn optimize_components(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut impl Rng,
) -> Result<ComponentOptimizationResult> {
    optimize_components_with(
        evaluator,
        initial_regions,
        design_space,
        layout,
        options,
        rng,
        None,
    )
}

/// Optimize native component regions with a reproducible local ChaCha8 generator.
/// The seed gives reproducible native samples; it does not imply NumPy sequence equality.
pub fn optimize_components_seeded(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    seed: u64,
) -> Result<ComponentOptimizationResult> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut result = optimize_components(
        evaluator,
        initial_regions,
        design_space,
        layout,
        options,
        &mut rng,
    )?;
    result.random_provenance = Some(RandomProvenance {
        algorithm: "ChaCha8Rng".into(),
        seed,
    });
    Ok(result)
}

/// Optimize native component regions and invoke an optional progress callback after each completed iteration.
/// Geometry/model/configuration failures remain distinct. Budget stops keep the last accepted regions.
/// Optional stored arrays are independent of callback delivery and the actual work counters.
/// Unavailable initial measurement returns a typed stop, unchanged regions, no final measure, and zero work counts.
pub fn optimize_components_with(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut impl Rng,
    mut progress: Option<&mut ComponentProgress<'_>>,
) -> Result<ComponentOptimizationResult> {
    let mut observe = |record: &ComponentIterationRecord| {
        progress.as_mut().is_some_and(|callback| callback(record))
    };
    let mut callbacks = ComponentSsoCallbacks {
        progress: Some(&mut observe),
        ..ComponentSsoCallbacks::default()
    };
    optimize_components_with_callbacks(
        evaluator,
        initial_regions,
        design_space,
        layout,
        options,
        rng,
        &mut callbacks,
    )
}

/// Optimize component geometry using checked mutable sampling, ranking, growth, shape, and ordering strategies.
/// Inputs and result signals match `optimize_components_with`. Callback failures remain explicit input or evaluator errors.
pub fn optimize_components_with_callbacks(
    evaluator: &mut impl DesignEvaluator,
    initial_regions: &[Region],
    design_space: &DesignBox,
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut impl Rng,
    callbacks: &mut ComponentSsoCallbacks<'_>,
) -> Result<ComponentOptimizationResult> {
    options.validate()?;
    validate_regions(initial_regions, layout, Some(design_space))?;
    for region in initial_regions {
        if let Some(dynamic) = region.as_dynamic() {
            dynamic
                .require_component_capabilities()
                .map_err(|error| match error {
                    RegionError::GeometryUnavailable {
                        status: GeometryStatus::CapabilityUnavailable,
                        message,
                    } => DesignOptError::InvalidInput(message),
                    other => region_error(other),
                })?;
            if callbacks.sampler.is_none()
                && !dynamic.capabilities().sampling
                && !dynamic.capabilities().rejection_sampling
            {
                return Err(DesignOptError::InvalidInput(
                    "dynamic component has no default sampling capability or custom sampler".into(),
                ));
            }
        }
    }
    let start = Instant::now();
    let mut regions = initial_regions.to_vec();
    let mut iterations = Vec::new();
    let initial_measurement = measure_regions(
        &regions,
        &options.trimming.measure,
        &options.trimming.geometry_work,
    )
    .and_then(|values| {
        proposal_product_measure(&regions, &values).map(|product| (values, product))
    });
    let (mut measures, _initial_measure) = match initial_measurement {
        Ok(value) => value,
        Err(error @ RegionError::CallbackFailure { .. }) => return Err(region_error(error)),
        Err(RegionError::InvalidInput(message)) => {
            return Err(DesignOptError::InvalidInput(message));
        }
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            return Ok(ComponentOptimizationResult {
                trimming_strategy_work: Vec::new(),
                final_leanness_status: None,
                final_leanness: None,
                leanness_candidates: 0,
                geometry_linear_programs: 0,
                provider_geometry_work: Vec::new(),
                geometry_linear_program_iterations: 0,
                geometry_cells: 0,
                leanness_cuts: 0,
                initial_regions: initial_regions.to_vec(),
                design_space: design_space.clone(),
                component_layout: layout.clone(),
                candidate_regions: regions,
                options: options.clone(),
                iterations,
                n_iterations: 0,
                evaluated_rows: 0,
                evaluation_batches: 0,
                sampler_proposals: 0,
                termination_reason: ComponentTerminationReason::NotRun,
                termination_reasons: vec![
                    ComponentTerminationReason::NotRun,
                    geometry_termination(status),
                ],
                has_useful_retained_evidence: false,
                geometry_status: Some(status),
                final_measure: None,
                final_component_measures: Vec::new(),
                elapsed_seconds: start.elapsed().as_secs_f64(),
                random_provenance: None,
            });
        }
    };
    let mut evaluated_rows = 0usize;
    let mut calls = 0usize;
    let mut sampler_proposals = 0usize;
    let mut n_iterations = 0usize;
    let mut termination = ComponentTerminationReason::NotRun;
    let mut geometry_status = None;
    let mut rate = if options.adaptive_growth {
        options
            .growth_rate
            .clamp(options.minimum_growth_rate, options.maximum_growth_rate)
    } else {
        options.growth_rate
    };
    let mut facts = TerminationFacts::default();

    let mut previous_evaluated: Option<ComponentTrimData> = None;
    let mut last_trimming_data: Option<ComponentTrimData> = None;
    let mut geometry_linear_programs = 0usize;
    let mut provider_geometry_work = Vec::new();
    let mut trimming_strategy_work = Vec::new();
    let mut geometry_linear_program_iterations = 0usize;
    let mut geometry_cells = 0usize;
    let mut leanness_candidates = 0usize;
    let mut leanness_cuts = 0usize;
    let (exploration_iterations, consolidation_iterations) = options.phase_iterations()?;
    facts.has_consolidation = consolidation_iterations > 0;
    'phases: for (phase, maximum) in [
        (OptimizationPhase::Exploration, exploration_iterations),
        (OptimizationPhase::Consolidation, consolidation_iterations),
    ] {
        let mut phase_evaluations = 0usize;
        let phase_cap = if phase == OptimizationPhase::Exploration {
            options.maximum_exploration_evaluations
        } else {
            options.maximum_consolidation_evaluations
        };
        let phase_index = if phase == OptimizationPhase::Exploration {
            0
        } else {
            1
        };
        for iteration in 0..maximum {
            let executed_rate = rate;
            let requested = options.sample_count(phase, iteration)?;
            let (minimum_padding, maximum_padding) = options.padding_limits(iteration)?;
            if phase_cap.is_some_and(|cap| requested > cap.saturating_sub(phase_evaluations)) {
                facts.phase_refused[phase_index] = true;
                break;
            }
            if options
                .maximum_function_evaluations
                .is_some_and(|cap| requested > cap.saturating_sub(evaluated_rows))
            {
                facts.total_refused = true;
                if options.phase_policy == ComponentPhasePolicy::Native {
                    break 'phases;
                }
                break;
            }
            let prior_regions = regions.clone();
            let pre_growth_measure =
                proposal_product_measure(&regions, &measures).map_err(region_error)?;
            let iteration_start = Instant::now();
            let mut timings = ComponentIterationTimings::default();
            let stage = Instant::now();
            let before = if phase == OptimizationPhase::Exploration {
                match regions
                    .iter()
                    .map(|region| region.expanded(rate, &options.trimming.geometry_work))
                    .collect::<RegionResult<Vec<_>>>()
                {
                    Ok(value) => value,
                    Err(error @ RegionError::CallbackFailure { .. }) => {
                        return Err(region_error(error));
                    }
                    Err(RegionError::InvalidInput(message)) => {
                        return Err(DesignOptError::InvalidInput(message));
                    }
                    Err(RegionError::GeometryUnavailable { status, .. }) => {
                        termination = geometry_termination(status);
                        geometry_status = Some(status);
                        break 'phases;
                    }
                }
            } else {
                regions.clone()
            };
            timings.grow = stage.elapsed().as_secs_f64();
            let measures_before = match measure_regions(
                &before,
                &options.trimming.measure,
                &options.trimming.geometry_work,
            ) {
                Ok(value) => value,
                Err(error @ RegionError::CallbackFailure { .. }) => {
                    return Err(region_error(error));
                }
                Err(RegionError::InvalidInput(message)) => {
                    return Err(DesignOptError::InvalidInput(message));
                }
                Err(RegionError::GeometryUnavailable { status, .. }) => {
                    termination = geometry_termination(status);
                    geometry_status = Some(status);
                    break 'phases;
                }
            };
            let stage = Instant::now();
            let sampling_controls = RegionSamplingOptions {
                maximum_padding: if options.use_padding {
                    maximum_padding.unwrap_or(usize::MAX)
                } else {
                    0
                },
                ..options.sampling.clone()
            };
            let mut sampled = sample_components_checked(
                &before,
                layout,
                requested,
                rng,
                &sampling_controls,
                &mut callbacks.sampler,
            )?;
            timings.sample = stage.elapsed().as_secs_f64();
            sampler_proposals += sampled.attempted_count;
            if sampled.termination != RegionSamplingTermination::Complete
                || sampled.samples.nrows() != requested
            {
                termination = ComponentTerminationReason::WorkLimit;
                break 'phases;
            }
            if options.use_padding && sampled.padding_samples.nrows() < minimum_padding {
                let missing = minimum_padding - sampled.padding_samples.nrows();
                if sampling_controls
                    .maximum_proposals
                    .is_some_and(|cap| missing > cap.saturating_sub(sampled.attempted_count))
                    || sampling_controls
                        .maximum_batches
                        .is_some_and(|cap| sampled.batches >= cap)
                {
                    termination = ComponentTerminationReason::WorkLimit;
                    break 'phases;
                }
                let bounds = combined_sampling_box(&before, layout)?;
                let supplement = if let Some(sampler) = callbacks.padding_sampler.as_mut() {
                    sampler.sample(&bounds, missing, rng)?
                } else {
                    sample_box(&bounds, missing, rng)?
                };
                validate_samples(supplement.view(), layout.dimension)?;
                if supplement.nrows() != missing
                    || bounds
                        .contains(supplement.view())?
                        .iter()
                        .any(|inside| !inside)
                {
                    return Err(DesignOptError::InvalidInput(
                        "padding sampler must return the requested rows inside the proposal box"
                            .into(),
                    ));
                }
                sampled.batches += 1;
                sampled.padding_samples = append_rows(&sampled.padding_samples, supplement.view())?;
                sampled.attempted_count += missing;
                sampler_proposals += missing;
            }
            let mut iteration_proposals = sampled.attempted_count;
            let stage = Instant::now();
            let evaluation = evaluator.evaluate(sampled.samples.view())?;
            evaluated_rows += sampled.samples.nrows();
            phase_evaluations += sampled.samples.nrows();
            facts.phase_rows[phase_index] = phase_evaluations;
            calls += 1;
            timings.evaluate = stage.elapsed().as_secs_f64();
            if evaluation.n_samples() != sampled.samples.nrows() {
                return Err(DesignOptError::Evaluation(
                    "component evaluator must return one row per design".into(),
                ));
            }
            let stage = Instant::now();
            let labels = label_evaluation_with_callbacks(
                &evaluation,
                options.requirement_space,
                &options.performance_scoring,
                &options.physical_scoring,
                options
                    .performance_weights
                    .as_ref()
                    .map(|weights| weights.view()),
                options
                    .physical_weights
                    .as_ref()
                    .map(|weights| weights.view()),
                &mut callbacks.scorers,
            )?;
            timings.label = stage.elapsed().as_secs_f64();
            let acceptable = labels.is_acceptable.iter().filter(|v| **v).count();
            let useful = labels.is_useful.iter().filter(|v| **v).count();
            let jointly = labels
                .is_acceptable
                .iter()
                .zip(&labels.is_useful)
                .filter(|(a, u)| **a && **u)
                .count();
            let purity = acceptable as f64 / sampled.samples.nrows() as f64;
            let rollback = jointly == 0
                || (phase == OptimizationPhase::Exploration
                    && options.adaptive_growth
                    && purity < options.minimum_purity_reset);
            let mut trim = None;
            let mut iteration_strategy_work = None;
            let mut strategy_component_measures = None;
            let mut lean_result = None;
            let mut preparation: Option<PreparedComponentEvidence> = None;
            let mut stop_after = false;
            let mut phase_converged = false;
            let purity_satisfied = phase == OptimizationPhase::Consolidation
                && !rollback
                && purity >= options.consolidation_purity;
            if phase == OptimizationPhase::Consolidation {
                facts.consolidation_pure = purity_satisfied;
            }
            let mut next_rate = rate;
            let mut growth_rate_update = None;
            let mut growth_rate_after_rollback = None;
            if phase == OptimizationPhase::Exploration {
                let stage = Instant::now();
                let grown =
                    proposal_product_measure(&before, &measures_before).map_err(region_error)?;
                let (next, update) = update_component_growth(
                    rate,
                    rollback,
                    purity,
                    grown,
                    pre_growth_measure,
                    layout.dimension,
                    options,
                    &mut callbacks.growth_adaptation,
                )?;
                next_rate = next;
                growth_rate_update = Some(update);
                if update == GrowthRateUpdate::ReducedAfterRollback {
                    growth_rate_after_rollback = Some(next);
                }
                timings.adapt_growth = stage.elapsed().as_secs_f64();
            }
            let mut pure_reused = 0;

            if rollback {
                if phase == OptimizationPhase::Consolidation {
                    facts.invalid_sample = true;
                    stop_after = true;
                }
            } else if (options.phase_policy == ComponentPhasePolicy::Source && purity_satisfied)
                || (options.phase_policy == ComponentPhasePolicy::Native
                    && phase == OptimizationPhase::Consolidation
                    && acceptable == sampled.samples.nrows()
                    && options.stop_on_pure_consolidation)
            {
                regions = before.clone();
                measures = measures_before.clone();
                let fresh = evaluated_evidence(sampled.samples.view(), &labels);
                let considered = if options.reuse_previous_samples
                    && let Some(previous) = &previous_evaluated
                {
                    append_trim_data(previous, &fresh)?
                } else {
                    fresh
                };
                pure_reused = considered.samples.nrows() - sampled.samples.nrows();
                if options.reuse_previous_samples {
                    previous_evaluated = Some(considered.clone());
                }
                last_trimming_data = Some(considered.clone());
                if options.apply_leanness == LeannessPolicy::Always {
                    let stage = Instant::now();
                    let lean = make_components_lean_with_ordering(
                        &regions,
                        layout,
                        &considered,
                        &options.trimming,
                        rng,
                        callbacks
                            .ordering
                            .as_mut()
                            .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
                    )?;
                    leanness_candidates += lean.candidates_evaluated;
                    leanness_cuts += lean.cuts_applied;
                    if lean.search_complete {
                        regions = lean.candidate_regions.clone();
                        measures = measure_regions(
                            &regions,
                            &options.trimming.measure,
                            &options.trimming.geometry_work,
                        )
                        .map_err(region_error)?;
                    } else {
                        let failure = if lean.status == ComponentTrimStatus::WorkLimit {
                            SsoTerminationReason::WorkLimit
                        } else {
                            SsoTerminationReason::GeometryUnavailable
                        };
                        if facts.incomplete_trim != Some(SsoTerminationReason::GeometryUnavailable)
                        {
                            facts.incomplete_trim = Some(failure);
                        }
                        geometry_status = geometry_status.or(lean.geometry_status);
                    }
                    timings.leanness = stage.elapsed().as_secs_f64();
                    lean_result = Some(lean);
                }
                phase_converged = options.phase_policy == ComponentPhasePolicy::Native
                    || !options.fixed_consolidation_iterations;
                if phase_converged {
                    termination = if phase == OptimizationPhase::Consolidation {
                        ComponentTerminationReason::ConsolidationComplete
                    } else {
                        ComponentTerminationReason::ExplorationConverged
                    };
                }
            } else {
                let stage = Instant::now();
                let prepared = prepare_component_evidence(
                    phase,
                    sampled.samples.view(),
                    &labels,
                    sampled.padding_samples.view(),
                    &before,
                    layout,
                    options,
                    rng,
                    previous_evaluated.as_ref(),
                    callbacks,
                )?;
                sampler_proposals += prepared.sampler_proposals;
                iteration_proposals += prepared.sampler_proposals;
                timings.prepare = stage.elapsed().as_secs_f64();
                if !prepared.complete {
                    termination = ComponentTerminationReason::WorkLimit;
                    break 'phases;
                }
                let stage = Instant::now();
                let mut selected = if callbacks.trimming.is_configured() {
                    let outcome = crate::component_strategies::trim_components_with_strategies(
                        crate::component_strategies::ComponentTrimmingInput {
                            regions: &before,
                            layout,
                            samples: prepared.data.samples.view(),
                            acceptable: prepared.data.acceptable.view(),
                            useful: prepared.data.useful.view(),
                            scores: prepared.data.score.view(),
                            protected: None,
                        },
                        &options.trimming,
                        rng,
                        callbacks
                            .ordering
                            .as_mut()
                            .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
                        &mut callbacks.trimming,
                    )?;
                    iteration_strategy_work = Some(outcome.work.clone());
                    strategy_component_measures = outcome.component_measures;
                    trimming_strategy_work.push(outcome.work.clone());
                    let Some(selected) = outcome.trimming else {
                        geometry_status = outcome.work.unavailable.first().copied();
                        termination = geometry_termination(
                            geometry_status.unwrap_or(GeometryStatus::WorkLimit),
                        );
                        break 'phases;
                    };
                    selected
                } else {
                    trim_components_with_ordering(
                        &before,
                        layout,
                        prepared.data.samples.view(),
                        prepared.data.acceptable.view(),
                        prepared.data.useful.view(),
                        prepared.data.score.view(),
                        &options.trimming,
                        rng,
                        callbacks
                            .ordering
                            .as_mut()
                            .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
                    )?
                };
                timings.trim = stage.elapsed().as_secs_f64();
                last_trimming_data = Some(prepared.data.clone());
                if phase == OptimizationPhase::Consolidation && options.reuse_previous_samples {
                    previous_evaluated = Some(prepared.considered.clone());
                }
                if selected.geometry_status.is_none() {
                    regions = selected.candidate_regions.clone();
                    for (component, region) in regions
                        .iter_mut()
                        .enumerate()
                        .filter(|_| iteration_strategy_work.is_none())
                    {
                        // Selected boxes already merged all supplied evidence in their complete final update.
                        // Replacing that definition would discard retained prior rows.
                        if selected.applied_box_components.contains(&component) {
                            continue;
                        }
                        let local = prepared
                            .data
                            .samples
                            .select(Axis(1), &layout.indices[component]);
                        *region = region.with_evidence(local.view()).map_err(region_error)?;
                    }
                    if options.apply_leanness == LeannessPolicy::Always {
                        let stage = Instant::now();
                        let lean = make_components_lean_with_ordering(
                            &regions,
                            layout,
                            &prepared.data,
                            &options.trimming,
                            rng,
                            callbacks
                                .ordering
                                .as_mut()
                                .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
                        )?;
                        leanness_candidates += lean.candidates_evaluated;
                        leanness_cuts += lean.cuts_applied;
                        if lean.search_complete {
                            regions = lean.candidate_regions.clone();
                        } else {
                            selected.search_complete = false;
                            selected.status = lean.status;
                            selected.geometry_status = lean.geometry_status;
                            let failure = if lean.status == ComponentTrimStatus::WorkLimit {
                                SsoTerminationReason::WorkLimit
                            } else {
                                SsoTerminationReason::GeometryUnavailable
                            };
                            if facts.incomplete_trim
                                != Some(SsoTerminationReason::GeometryUnavailable)
                            {
                                facts.incomplete_trim = Some(failure);
                            }
                            geometry_status = geometry_status.or(lean.geometry_status);
                        }
                        timings.leanness = stage.elapsed().as_secs_f64();
                        lean_result = Some(lean);
                    }
                    measures = if let Some(values) = strategy_component_measures
                        .take()
                        .filter(|_| lean_result.is_none())
                    {
                        values
                    } else {
                        measure_regions(
                            &regions,
                            &options.trimming.measure,
                            &options.trimming.geometry_work,
                        )
                        .map_err(region_error)?
                    };
                } else {
                    geometry_status = selected.geometry_status;
                }
                if !selected.search_complete {
                    let failure = if selected.status == ComponentTrimStatus::WorkLimit {
                        SsoTerminationReason::WorkLimit
                    } else {
                        SsoTerminationReason::GeometryUnavailable
                    };
                    if facts.incomplete_trim != Some(SsoTerminationReason::GeometryUnavailable) {
                        facts.incomplete_trim = Some(failure);
                    }
                }
                preparation = Some(prepared);
                trim = Some(selected);
            }
            let stage = Instant::now();
            let geometry_evidence = if options.phase_policy == ComponentPhasePolicy::Source
                && phase == OptimizationPhase::Exploration
                && trim.is_some()
                && (options.save_geometry_change
                    || (!options.fixed_exploration_iterations
                        && !stop_after
                        && trim.as_ref().is_some_and(|value| value.search_complete)
                        && purity >= options.exploration_purity))
            {
                prior_regions
                    .iter()
                    .zip(&regions)
                    .map(|(prior, current)| {
                        component_geometry_change_with_policy(
                            prior,
                            current,
                            &options.trimming.geometry_work,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            for evidence in &geometry_evidence {
                if !evidence.native_work_applicable {
                    provider_geometry_work.push(evidence.provider_work.clone());
                }
                geometry_linear_programs += evidence.linear_programs;
                geometry_linear_program_iterations += evidence.linear_program_iterations;
                geometry_cells += evidence.geometry_cells;
            }
            if !options.fixed_exploration_iterations
                && !stop_after
                && trim.as_ref().is_some_and(|value| value.search_complete)
                && purity >= options.exploration_purity
                && !geometry_evidence.is_empty()
            {
                facts.geometry_incomplete = geometry_evidence.iter().any(|value| !value.complete);
            }
            if !options.fixed_exploration_iterations
                && !stop_after
                && trim.as_ref().is_some_and(|value| value.search_complete)
                && purity >= options.exploration_purity
                && !geometry_evidence.is_empty()
                && geometry_evidence.iter().all(|value| {
                    value.complete
                        && value
                            .change
                            .is_some_and(|change| change <= options.exploration_geometry_tolerance)
                })
            {
                phase_converged = true;
                termination = if phase == OptimizationPhase::Consolidation {
                    ComponentTerminationReason::ConsolidationComplete
                } else {
                    ComponentTerminationReason::ExplorationConverged
                };
            }
            timings.convergence = stage.elapsed().as_secs_f64();
            rate = next_rate;
            if phase_converged && phase == OptimizationPhase::Exploration {
                facts.exploration_converged = true;
            }
            n_iterations += 1;
            if !stop_after && !phase_converged {
                termination = ComponentTerminationReason::IterationLimit;
            }
            timings.total = iteration_start.elapsed().as_secs_f64();
            let record = ComponentIterationRecord {
                trimming_timings: trim.as_ref().and_then(|value| value.timings.clone()),
                trimming_strategy_work: iteration_strategy_work.clone(),
                phase_converged,
                geometry_evidence,
                generated_padding: sampled.padding_samples.nrows(),
                used_padding: preparation.as_ref().map_or(0, |value| value.padding_used),
                shape_samples_count: preparation.as_ref().map_or(0, |value| value.shapes.nrows()),
                reused_samples: preparation
                    .as_ref()
                    .map_or(pure_reused, |value| value.reused),
                padding_samples: options
                    .retain_padding_samples
                    .then_some(sampled.padding_samples),
                shape_samples: if options.retain_shape_samples {
                    preparation.as_ref().map(|value| value.shapes.clone())
                } else {
                    None
                },
                trimming_data: if options.retain_trimming_samples {
                    preparation.as_ref().map(|value| value.data.clone())
                } else {
                    None
                },
                leanness_search_complete: lean_result.as_ref().map(|value| value.search_complete),
                leanness_candidates: lean_result
                    .as_ref()
                    .map_or(0, |value| value.candidates_evaluated),
                leanness_cuts: lean_result.as_ref().map_or(0, |value| value.cuts_applied),
                leanness: if options.retain_trimming {
                    lean_result
                } else {
                    None
                },
                iteration: iteration + 1,
                phase,
                number_samples: sampled.samples.nrows(),
                number_acceptable: acceptable,
                number_useful: useful,
                number_joint: jointly,
                purity,
                growth_rate: (phase == OptimizationPhase::Exploration).then_some(executed_rate),
                growth_rate_update,
                growth_rate_after_rollback,
                rolled_back: rollback,
                measures_before,
                measures_after: measures.clone(),
                regions_before: options.retain_regions.then(|| before.clone()),
                regions_after: options.retain_regions.then(|| regions.clone()),
                samples: options.retain_samples.then_some(sampled.samples),
                evaluation: options.retain_evaluations.then_some(evaluation),
                labels: options.retain_evaluations.then_some(labels),
                trimming_status: trim.as_ref().map(|value| value.status),
                trimming_search_complete: trim.as_ref().and_then(|value| {
                    if value.status == ComponentTrimStatus::CompletionUnavailable {
                        iteration_strategy_work
                            .as_ref()
                            .and_then(|work| work.external.as_ref())
                            .and_then(|work| work.search_complete)
                    } else {
                        Some(value.search_complete)
                    }
                }),
                residual_exclusions: trim.as_ref().map(|value| value.residual_exclusions),
                trimming_passes: trim.as_ref().map_or(0, |value| value.passes_completed),
                trimming_candidates: trim.as_ref().map_or(0, |value| value.candidates_evaluated),
                trimming: if options.retain_trimming { trim } else { None },
                sampler_proposals: iteration_proposals,
                timings,
            };
            let callback_stop = callbacks
                .progress
                .as_mut()
                .is_some_and(|callback| callback(&record));
            if options.retain_iterations {
                iterations.push(record);
            }
            if callback_stop {
                termination = ComponentTerminationReason::Stopped;
                break 'phases;
            }
            if stop_after {
                break 'phases;
            }
            if phase_converged {
                if options.phase_policy == ComponentPhasePolicy::Native {
                    break 'phases;
                }
                break;
            }
        }
    }
    let mut final_leanness = None;
    if options.apply_leanness != LeannessPolicy::Never
        && let Some(data) = &last_trimming_data
    {
        let lean = make_components_lean_with_ordering(
            &regions,
            layout,
            data,
            &options.trimming,
            rng,
            callbacks
                .ordering
                .as_mut()
                .map(|ordering| &mut **ordering as &mut dyn BoxOrdering),
        )?;
        leanness_candidates += lean.candidates_evaluated;
        leanness_cuts += lean.cuts_applied;
        if lean.search_complete {
            regions = lean.candidate_regions.clone();
            measures = measure_regions(
                &regions,
                &options.trimming.measure,
                &options.trimming.geometry_work,
            )
            .map_err(region_error)?;
        } else {
            termination = leanness_termination(termination, &lean);
            geometry_status = geometry_status.or(lean.geometry_status);
        }
        final_leanness = Some(lean);
    }
    if let Some(data) = &last_trimming_data {
        let local =
            component_membership(&regions, layout, data.samples.view()).map_err(region_error)?;
        let inside = intersect_membership(&local, data.samples.nrows());
        facts.useful_witness = (0..inside.len()).any(|row| {
            inside[row] && data.acceptable[row] && data.useful[row] && !data.is_auxiliary[row]
        });
    }
    facts.work_stop = match termination {
        ComponentTerminationReason::WorkLimit => Some(SsoTerminationReason::WorkLimit),
        ComponentTerminationReason::GeometryUnavailable => {
            Some(SsoTerminationReason::GeometryUnavailable)
        }
        _ => None,
    };
    facts.stopped = termination == ComponentTerminationReason::Stopped;
    let termination_reasons: Vec<ComponentTerminationReason> = facts
        .classify(
            options.maximum_function_evaluations,
            [
                options.maximum_exploration_evaluations,
                options.maximum_consolidation_evaluations,
            ],
        )
        .into_iter()
        .map(component_stop_reason)
        .collect();
    let final_measure = match product_measure(&measures) {
        Ok(value) => Some(value),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::CapabilityUnavailable,
            ..
        }) => None,
        Err(error) => return Err(region_error(error)),
    };
    Ok(ComponentOptimizationResult {
        trimming_strategy_work,
        final_leanness_status: final_leanness.as_ref().map(|value| value.status),
        final_leanness: if options.retain_trimming {
            final_leanness
        } else {
            None
        },
        leanness_candidates,
        geometry_linear_programs,
        provider_geometry_work,
        geometry_linear_program_iterations,
        geometry_cells,
        leanness_cuts,
        initial_regions: initial_regions.to_vec(),
        design_space: design_space.clone(),
        component_layout: layout.clone(),
        candidate_regions: regions,
        options: options.clone(),
        iterations,
        n_iterations,
        evaluated_rows,
        evaluation_batches: calls,
        sampler_proposals,
        termination_reason: termination_reasons[0],
        termination_reasons,
        has_useful_retained_evidence: facts.useful_witness,
        geometry_status,
        final_measure,
        final_component_measures: measures,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        random_provenance: None,
    })
}

/// Adapt a finite nonnegative rate using purity in `[0,1]`, nonnegative finite sizes, and positive dimension.
/// Source clipping order is purity, built-in factor, then rate. Full purity bypasses every clip.
/// Return the clipped adapted rate, or the unchanged input rate for that explicit bypass.
pub fn adapt_component_growth(
    rate: f64,
    purity: f64,
    grown: f64,
    previous: f64,
    dimension: usize,
    options: &ComponentSsoOptions,
) -> Result<f64> {
    adapt_component_growth_with(rate, purity, grown, previous, dimension, options, &mut None)
}

/// Adapt growth with an optional custom multiplier and the same source clipping and bypass rules.
/// The callback receives clipped purity, target, positive dimension, and the accepted added-volume fraction.
/// A nonfinite fraction marks unavailable added-volume evidence. The returned multiplier must be finite and nonnegative.
pub fn adapt_component_growth_with(
    rate: f64,
    purity: f64,
    grown: f64,
    previous: f64,
    dimension: usize,
    options: &ComponentSsoOptions,
    custom: &mut Option<&mut BoxGrowthAdaptation<'_>>,
) -> Result<f64> {
    options.validate()?;
    if !rate.is_finite()
        || rate < 0.0
        || !purity.is_finite()
        || !(0.0..=1.0).contains(&purity)
        || !grown.is_finite()
        || grown < 0.0
        || !previous.is_finite()
        || previous < 0.0
        || dimension == 0
    {
        return Err(DesignOptError::InvalidInput(
            "component adaptation inputs must be finite in their declared nonnegative domains"
                .into(),
        ));
    }
    if custom.is_none() && options.growth_policy == ComponentGrowthPolicy::PurityRatio {
        return Ok(
            (rate * (purity / options.target_accepted_fraction).clamp(0.5, 2.0))
                .clamp(options.minimum_growth_rate, options.maximum_growth_rate),
        );
    }
    if purity >= 1.0 && options.do_not_adapt_on_full_purity {
        return Ok(rate);
    }
    let clipped = purity.clamp(
        options.minimum_purity_for_adaptation,
        options.maximum_purity_for_adaptation,
    );
    let increase = grown - previous;
    if increase <= 0.0 {
        return Ok(rate);
    }
    let accepted = if increase == 0.0 {
        f64::NAN
    } else {
        (grown * clipped - previous).max(0.0) / increase
    };
    let factor = if let Some(callback) = custom.as_mut() {
        callback(
            clipped,
            options.target_accepted_fraction,
            dimension,
            accepted,
        )?
    } else {
        growth_rate_multiplier(
            clipped,
            options.target_accepted_fraction,
            dimension,
            accepted,
            options.growth_adaptation,
        )?
    };
    if !factor.is_finite() || factor < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "custom component growth must return a finite nonnegative multiplier".into(),
        ));
    }
    Ok(
        (rate * factor.clamp(options.minimum_growth_factor, options.maximum_growth_factor))
            .clamp(options.minimum_growth_rate, options.maximum_growth_rate),
    )
}

/// Assembled evaluated and auxiliary evidence for one completed preparation request.
struct PreparedComponentEvidence {
    data: ComponentTrimData,
    considered: ComponentTrimData,
    shapes: Array2<f64>,
    padding_used: usize,
    reused: usize,
    sampler_proposals: usize,
    complete: bool,
}

/// Copy evaluated rows and model-derived labels into trimming evidence with no auxiliary rows.
fn evaluated_evidence(samples: ArrayView2<'_, f64>, labels: &DesignLabels) -> ComponentTrimData {
    ComponentTrimData {
        samples: samples.to_owned(),
        acceptable: labels.is_acceptable.clone(),
        useful: labels.is_useful.clone(),
        score: labels.score.clone(),
        is_auxiliary: Array1::from_elem(samples.nrows(), false),
    }
}

/// Concatenate aligned trimming evidence while preserving all model labels and auxiliary flags.
fn append_trim_data(
    first: &ComponentTrimData,
    second: &ComponentTrimData,
) -> Result<ComponentTrimData> {
    let join_bool =
        |a: &Array1<bool>, b: &Array1<bool>| Array1::from_iter(a.iter().chain(b).copied());
    Ok(ComponentTrimData {
        samples: append_rows(&first.samples, second.samples.view())?,
        acceptable: join_bool(&first.acceptable, &second.acceptable),
        useful: join_bool(&first.useful, &second.useful),
        score: Array1::from_iter(first.score.iter().chain(&second.score).copied()),
        is_auxiliary: join_bool(&first.is_auxiliary, &second.is_auxiliary),
    })
}

/// Construct the containing full-design proposal box from ordered local component boxes.
fn combined_sampling_box(regions: &[Region], layout: &ComponentLayout) -> Result<DesignBox> {
    let mut lower = Array1::zeros(layout.dimension);
    let mut upper = Array1::zeros(layout.dimension);
    for (component, region) in regions.iter().enumerate() {
        for (j, &column) in layout.indices[component].iter().enumerate() {
            lower[column] = region.sampling_box().lower()[j];
            upper[column] = region.sampling_box().upper()[j];
        }
    }
    DesignBox::new(lower, upper)
}

/// Combine current/reused evaluated evidence, then unevaluated shapes and padding with source fixed labels.
/// Consolidation reuse stores evaluated evidence only. Every synthetic row remains auxiliary for leanness.
#[allow(clippy::too_many_arguments)]
fn prepare_component_evidence(
    phase: OptimizationPhase,
    samples: ArrayView2<'_, f64>,
    labels: &DesignLabels,
    padding: ArrayView2<'_, f64>,
    regions: &[Region],
    layout: &ComponentLayout,
    options: &ComponentSsoOptions,
    rng: &mut impl Rng,
    previous: Option<&ComponentTrimData>,
    callbacks: &mut ComponentSsoCallbacks<'_>,
) -> Result<PreparedComponentEvidence> {
    let fresh = evaluated_evidence(samples, labels);
    let considered = if phase == OptimizationPhase::Consolidation && options.reuse_previous_samples
    {
        if let Some(previous) = previous {
            append_trim_data(previous, &fresh)?
        } else {
            fresh
        }
    } else {
        fresh
    };
    let mut result = PreparedComponentEvidence {
        reused: considered.samples.nrows() - samples.nrows(),
        data: considered.clone(),
        considered,
        shapes: Array2::zeros((0, layout.dimension)),
        padding_used: 0,
        sampler_proposals: 0,
        complete: true,
    };
    let policy = if phase == OptimizationPhase::Exploration {
        options.shape_exploration
    } else {
        options.shape_consolidation
    };
    if let Some(policy) = policy {
        let controls = RegionSamplingOptions {
            maximum_padding: 0,
            ..options.sampling.clone()
        };
        let shaped = if let Some(shape_sampler) = callbacks.shape_sampler.as_mut() {
            let mut candidate = callbacks
                .sampler
                .as_mut()
                .map(|sampler| &mut **sampler as &mut dyn ComponentSampler);
            let mut shape_controls = ComponentShapeControls {
                sampling: &controls,
                sampler: &mut candidate,
            };
            shape_sampler.sample(regions, layout, policy, rng, &mut shape_controls)?
        } else {
            sample_component_shapes_with_sampler(
                regions,
                layout,
                policy,
                rng,
                &controls,
                &mut callbacks.sampler,
            )?
        };
        validate_component_sample(&shaped, layout, &controls)?;
        if shaped.padding_samples.nrows() != 0
            || combined_sampling_box(regions, layout)?
                .contains(shaped.samples.view())?
                .iter()
                .any(|inside| !inside)
        {
            return Err(DesignOptError::InvalidInput(
                "shape sampler must return no padding and keep rows inside the proposal box".into(),
            ));
        }
        result.sampler_proposals = shaped.attempted_count;
        result.shapes = shaped.samples;
        if shaped.termination != RegionSamplingTermination::Complete {
            result.complete = false;
            return Ok(result);
        }
        let useful = if phase == OptimizationPhase::Exploration {
            options.shape_samples_useful_exploration
        } else {
            options.shape_samples_useful_consolidation
        };
        let count = result.shapes.nrows();
        let shape_data = ComponentTrimData {
            samples: result.shapes.clone(),
            acceptable: Array1::from_elem(count, true),
            useful: Array1::from_elem(count, useful),
            score: Array1::zeros(count),
            is_auxiliary: Array1::from_elem(count, true),
        };
        result.data = append_trim_data(&result.data, &shape_data)?;
    }
    if options.use_padding && padding.nrows() > 0 {
        let count = padding.nrows();
        let padding_data = ComponentTrimData {
            samples: padding.to_owned(),
            acceptable: Array1::from_elem(count, true),
            useful: Array1::from_elem(count, false),
            score: Array1::from_elem(count, -1.0),
            is_auxiliary: Array1::from_elem(count, true),
        };
        result.data = append_trim_data(&result.data, &padding_data)?;
        result.padding_used = count;
    }
    Ok(result)
}

/// Preserve an existing numerical-geometry stop when a later work-limited final leanness pass also stops.
fn leanness_termination(
    previous: ComponentTerminationReason,
    lean: &ComponentLeannessResult,
) -> ComponentTerminationReason {
    if previous == ComponentTerminationReason::GeometryUnavailable {
        previous
    } else if lean.status == ComponentTrimStatus::WorkLimit {
        ComponentTerminationReason::WorkLimit
    } else {
        ComponentTerminationReason::GeometryUnavailable
    }
}

/// Sample statistics used to compare complete concrete trial geometries.
struct TrimStatistics {
    viable: usize,
    residual: usize,
    nonexcluded: usize,
    local_removed: usize,
    local_viable: usize,
    local_nonexcluded: usize,
    weighted_measure: f64,
}

/// A candidate selected from actual trial membership for one rejected design.
/// A missing region means box membership avoided construction. Original box labels permit a complete selected update.
/// Immutable input samples and layout reproduce its fit rows when the selected cut is applied.
struct SelectedCut {
    keeps_anchor: bool,
    component: usize,
    cut: RegionCut,
    region: Option<Region>,
    refit_retained: Option<Array1<bool>>,
    membership_helper: bool,
    product_inside: Array1<bool>,
    component_inside: Array1<bool>,
    measure: Option<MeasureEstimate>,
    statistics: TrimStatistics,
}

/// One individually verified leanness cut and its actual current-member removal mask.
struct SafeLeannessCut {
    cut: RegionCut,
    region: Region,
    removed: Array1<bool>,
}

/// Stack equal-width sample matrices, preserving their row order. Return an input error for shape mismatch.
fn append_rows(first: &Array2<f64>, second: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    ndarray::concatenate(Axis(0), &[first.view(), second])
        .map_err(|error| DesignOptError::InvalidInput(error.to_string()))
}

/// Copy unique eligible inside/outside shape rows from each region in stable lexicographic coordinate order.
/// Only retained shape evidence inside the current proposal box can become synthetic full-design evidence.
fn shape_evidence(regions: &[Region], inside: Option<bool>) -> Result<Vec<Array2<f64>>> {
    let mut groups = Vec::new();
    for region in regions {
        let mut rows: Vec<Array1<f64>> = Vec::new();
        if let Some(definition) = region.definition() {
            let eligible = region
                .sampling_box()
                .contains(definition.samples().view())?;
            for (i, row) in definition.samples().rows().into_iter().enumerate() {
                if definition.is_shape()[i]
                    && inside.is_none_or(|inside| definition.is_inside()[i] == inside)
                    && eligible[i]
                    && !rows.iter().any(|old| old.view() == row)
                {
                    rows.push(row.to_owned());
                }
            }
        }
        rows.sort_by(|a, b| {
            a.iter()
                .zip(b)
                .map(|(x, y)| x.total_cmp(y))
                .find(|order| !order.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut points = Array2::zeros((rows.len(), region.bounds().dimension()));
        for (i, row) in rows.iter().enumerate() {
            points.row_mut(i).assign(row);
        }
        groups.push(points);
    }
    Ok(groups)
}

/// Validate finite full-design trimming rows and aligned masks/scores. Positive infinity remains a valid rejected score.
fn validate_trim_data(data: &ComponentTrimData, dimension: usize) -> Result<()> {
    validate_samples(data.samples.view(), dimension)?;
    let rows = data.samples.nrows();
    if data.acceptable.len() != rows
        || data.useful.len() != rows
        || data.score.len() != rows
        || data.is_auxiliary.len() != rows
        || data
            .score
            .iter()
            .any(|value| value.is_nan() || *value == f64::NEG_INFINITY)
    {
        return Err(DesignOptError::InvalidInput(
            "component trimming labels and scores must align with finite design rows".into(),
        ));
    }
    Ok(())
}

/// Mark incomplete leanness without replacing verified safe geometry by a failed trial.
fn note_leanness_unavailable(result: &mut ComponentLeannessResult, status: GeometryStatus) {
    result.search_complete = false;
    result.geometry_status.get_or_insert(status);
    if status == GeometryStatus::WorkLimit {
        result.status = ComponentTrimStatus::WorkLimit;
    } else if result.status != ComponentTrimStatus::WorkLimit {
        result.status = ComponentTrimStatus::GeometryUnavailable;
    }
}

/// Lexicographic complete-pass rank: viable retention, fewer exclusions, then nonexcluded retention.
type PassRanking = (usize, std::cmp::Reverse<usize>, usize);

/// Compare cuts with the explicit sample-count or measure policy. Exact ties preserve proposal order.
fn better_cut(
    candidate: &TrimStatistics,
    old: &TrimStatistics,
    ranking: ComponentCutRanking,
) -> bool {
    if ranking == ComponentCutRanking::ViableThenMeasure {
        candidate.viable > old.viable
            || (candidate.viable == old.viable
                && (candidate.weighted_measure > old.weighted_measure
                    || (candidate.weighted_measure == old.weighted_measure
                        && candidate.residual < old.residual)))
    } else {
        (
            candidate.viable,
            std::cmp::Reverse(candidate.residual),
            candidate.local_removed,
            candidate.local_viable,
            candidate.local_nonexcluded,
        ) > (
            old.viable,
            std::cmp::Reverse(old.residual),
            old.local_removed,
            old.local_viable,
            old.local_nonexcluded,
        )
    }
}

/// Compute full-product membership by intersecting all local component labels.
fn component_membership(
    regions: &[Region],
    layout: &ComponentLayout,
    samples: ArrayView2<'_, f64>,
) -> RegionResult<Vec<Array1<bool>>> {
    let mut inside = Vec::new();
    for (component, region) in regions.iter().enumerate() {
        let local = samples.select(Axis(1), &layout.indices[component]);
        let labels = region.classify(local.view())?.is_inside;
        inside.push(labels);
    }
    Ok(inside)
}

/// Intersect one membership vector per component into aligned full-product labels.
fn intersect_membership(components: &[Array1<bool>], rows: usize) -> Array1<bool> {
    Array1::from_shape_fn(rows, |i| components.iter().all(|inside| inside[i]))
}

/// Measure each concrete region with complete work limits and deterministic local estimate seeds.
fn measure_regions(
    regions: &[Region],
    options: &MeasureOptions,
    policy: &GeometryWorkPolicy,
) -> RegionResult<Vec<MeasureEstimate>> {
    regions
        .iter()
        .map(|region| estimate_measure(region, options, policy))
        .collect()
}

/// Multiply nonnegative component measures in logarithmic coordinates and reject unrepresentable positive products.
pub(crate) fn product_measure(measures: &[MeasureEstimate]) -> RegionResult<f64> {
    let values = measures
        .iter()
        .map(|estimate| {
            estimate
                .value
                .ok_or_else(|| RegionError::GeometryUnavailable {
                    status: GeometryStatus::CapabilityUnavailable,
                    message: "component measure is unavailable".into(),
                })
        })
        .collect::<RegionResult<Vec<_>>>()?;
    if values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            message: "component measure is invalid".into(),
        });
    }
    if values.contains(&0.0) {
        return Ok(0.0);
    }
    let product = values.iter().map(|value| value.ln()).sum::<f64>().exp();
    if !product.is_finite() || product <= 0.0 {
        return Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            message: "component product measure is unrepresentable".into(),
        });
    }
    Ok(product)
}

/// Calculate selected viable/residual counts and sampled-usefulness-weighted product measure.
fn sample_statistics(
    inside: &Array1<bool>,
    viable: ArrayView1<'_, bool>,
    useful: ArrayView1<'_, bool>,
    exclude: ArrayView1<'_, bool>,
    measures: &[MeasureEstimate],
) -> RegionResult<TrimStatistics> {
    let n = inside.iter().filter(|v| **v).count();
    let retained_viable = (0..inside.len())
        .filter(|&i| inside[i] && viable[i])
        .count();
    let retained_useful = (0..inside.len())
        .filter(|&i| inside[i] && useful[i])
        .count();
    let residual = (0..inside.len())
        .filter(|&i| inside[i] && exclude[i])
        .count();
    let fraction = if n == 0 {
        0.0
    } else {
        retained_useful as f64 / n as f64
    };
    let weighted_measure = product_measure(measures)? * fraction;
    let nonexcluded = (0..inside.len())
        .filter(|&i| inside[i] && !exclude[i])
        .count();
    Ok(TrimStatistics {
        viable: retained_viable,
        residual,
        nonexcluded,
        local_removed: 0,
        local_viable: 0,
        local_nonexcluded: 0,
        weighted_measure,
    })
}

/// Record the first unavailable geometry while preserving the selected valid result.
fn note_unavailable(result: &mut ComponentTrimResult, status: GeometryStatus) {
    result.search_complete = false;
    result.geometry_status.get_or_insert(status);
    if status == GeometryStatus::WorkLimit {
        result.status = ComponentTrimStatus::WorkLimit;
    } else if result.status != ComponentTrimStatus::WorkLimit {
        result.status = ComponentTrimStatus::GeometryUnavailable;
    }
}

/// Check region dimensions, complete layout, and optional exact correspondence to the projected outer domain.
fn validate_regions(
    regions: &[Region],
    layout: &ComponentLayout,
    domain: Option<&DesignBox>,
) -> Result<()> {
    if regions.len() != layout.n_components()
        || domain.is_some_and(|bounds| bounds.dimension() != layout.dimension)
    {
        return Err(DesignOptError::InvalidInput(
            "component region count and full-domain dimension must match the layout".into(),
        ));
    }
    for (component, region) in regions.iter().enumerate() {
        if region.bounds().dimension() != layout.indices[component].len() {
            return Err(DesignOptError::InvalidInput(
                "region width differs from its component layout".into(),
            ));
        }
        if let Some(bounds) = domain
            && *region.bounds() != layout.project_box(bounds, component)?
        {
            return Err(DesignOptError::InvalidInput(
                "region outer bounds differ from the projected design domain".into(),
            ));
        }
    }
    Ok(())
}

/// Validate finite sample-major full designs of the declared positive dimension.
fn validate_samples(samples: ArrayView2<'_, f64>, dimension: usize) -> Result<()> {
    if samples.ncols() != dimension || samples.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "component samples must be finite full-design rows".into(),
        ));
    }
    Ok(())
}

/// Convert a region error into the shared core error type at public component boundaries.
fn region_error(error: RegionError) -> DesignOptError {
    match error {
        RegionError::InvalidInput(message) => DesignOptError::InvalidInput(message),
        RegionError::CallbackFailure { operation, message } => {
            DesignOptError::Evaluation(format!("region callback {operation} failed: {message}"))
        }
        other => DesignOptError::Numerical(other.to_string()),
    }
}

/// Map unavailable geometry to an ordinary workflow stop, preserving work caps separately.
fn geometry_termination(status: GeometryStatus) -> ComponentTerminationReason {
    if status == GeometryStatus::WorkLimit {
        ComponentTerminationReason::WorkLimit
    } else {
        ComponentTerminationReason::GeometryUnavailable
    }
}

/// Convert shared stopping facts into the component result enum without losing any reason.
fn component_stop_reason(reason: SsoTerminationReason) -> ComponentTerminationReason {
    match reason {
        SsoTerminationReason::NotRun => ComponentTerminationReason::NotRun,
        SsoTerminationReason::NoValidSample => ComponentTerminationReason::NoValidSample,
        SsoTerminationReason::ConsolidationComplete => {
            ComponentTerminationReason::ConsolidationComplete
        }
        SsoTerminationReason::ExplorationConverged => {
            ComponentTerminationReason::ExplorationConverged
        }
        SsoTerminationReason::WorkLimit => ComponentTerminationReason::WorkLimit,
        SsoTerminationReason::GeometryUnavailable => {
            ComponentTerminationReason::GeometryUnavailable
        }
        SsoTerminationReason::GeometryIncomplete => ComponentTerminationReason::GeometryIncomplete,
        SsoTerminationReason::EvaluationLimit => ComponentTerminationReason::EvaluationLimit,
        SsoTerminationReason::ConsolidationEvaluationLimit => {
            ComponentTerminationReason::ConsolidationEvaluationLimit
        }
        SsoTerminationReason::ExplorationEvaluationLimit => {
            ComponentTerminationReason::ExplorationEvaluationLimit
        }
        SsoTerminationReason::IterationLimit => ComponentTerminationReason::IterationLimit,
        SsoTerminationReason::Stopped => ComponentTerminationReason::Stopped,
    }
}

/// Update component growth from rollback, purity, and measured product increase.
/// Inputs have the same domains as adapt_component_growth_with; output includes its decision.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep rollback, purity, measured product sizes, dimension, and the mutable growth policy explicit."
)]
fn update_component_growth(
    rate: f64,
    rollback: bool,
    purity: f64,
    grown: f64,
    previous: f64,
    dimension: usize,
    options: &ComponentSsoOptions,
    custom: &mut Option<&mut BoxGrowthAdaptation<'_>>,
) -> Result<(f64, GrowthRateUpdate)> {
    if !options.adaptive_growth {
        return Ok((rate, GrowthRateUpdate::NotAdaptive));
    }
    if rollback {
        return Ok((
            (rate * crate::workflow::rollback_growth_factor(options.minimum_growth_factor))
                .clamp(options.minimum_growth_rate, options.maximum_growth_rate),
            GrowthRateUpdate::ReducedAfterRollback,
        ));
    }
    if purity >= 1.0 && options.do_not_adapt_on_full_purity {
        return Ok((rate, GrowthRateUpdate::SkippedFullPurity));
    }
    if !(grown - previous).is_finite() {
        return Ok((rate, GrowthRateUpdate::SkippedUnavailableMeasure));
    }
    if grown <= previous {
        return Ok((rate, GrowthRateUpdate::SkippedNoMeasuredIncrease));
    }
    Ok((
        adapt_component_growth_with(rate, purity, grown, previous, dimension, options, custom)?,
        GrowthRateUpdate::Adapted,
    ))
}

impl ComponentSsoOptions {
    /// Validate a numeric seed before converting it into explicit region objects.
    /// A flat seed requires positive effective growth when exploration is enabled.
    /// Explicit region inputs must bypass this numeric-input check.
    pub fn validate_numeric_seed(&self, initial: &DesignBox) -> Result<()> {
        let (exploration, _) = self.phase_iterations()?;
        let rate = if self.adaptive_growth {
            self.growth_rate
                .clamp(self.minimum_growth_rate, self.maximum_growth_rate)
        } else {
            self.growth_rate
        };
        if exploration > 0
            && rate == 0.0
            && initial
                .lower()
                .iter()
                .zip(initial.upper())
                .any(|(lower, upper)| lower == upper)
        {
            return Err(DesignOptError::InvalidInput("a numeric initial design with a zero-width interval needs positive effective growth".into()));
        }
        Ok(())
    }
}

/// Estimate viable volume from a retained full-design sample mask.
/// Return viable count divided by all rows in their bounding box, times its volume.
/// Empty or single-point viable sets have zero volume. The core measure can return final overflow or underflow.
pub(crate) fn viable_box_volume(
    samples: ArrayView2<'_, f64>,
    retained: &Array1<bool>,
) -> Result<f64> {
    if retained.len() != samples.nrows() {
        return Err(DesignOptError::InvalidInput(
            "viable volume mask must align with samples".into(),
        ));
    }
    let indices: Vec<usize> = retained
        .iter()
        .enumerate()
        .filter_map(|(row, keep)| keep.then_some(row))
        .collect();
    if indices.is_empty() {
        return Ok(0.0);
    }
    let mut lower = samples.row(indices[0]).to_owned();
    let mut upper = lower.clone();
    for &row in &indices[1..] {
        for column in 0..samples.ncols() {
            lower[column] = lower[column].min(samples[[row, column]]);
            upper[column] = upper[column].max(samples[[row, column]]);
        }
    }
    let bounds = DesignBox::new(lower, upper)?;
    let count = bounds
        .contains(samples)?
        .iter()
        .filter(|inside| **inside)
        .count();
    designopt_core::box_measure(&bounds, indices.len() as f64 / count as f64, None, None)
}

/// Size optimizer proposals using actual measures or the explicit sampling-box convention.
/// Missing geometric estimates stay None in retained records. This temporary numeric size
/// supports growth and sampling only; it does not assert a measured or certified region volume.
fn proposal_product_measure(regions: &[Region], measures: &[MeasureEstimate]) -> RegionResult<f64> {
    let mut sizing = Vec::with_capacity(measures.len());
    for (region, estimate) in regions.iter().zip(measures) {
        let mut temporary = estimate.clone();
        if temporary.value.is_none() {
            temporary.value = Some(
                designopt_core::box_measure(region.sampling_box(), 1.0, None, None)
                    .map_err(|error| RegionError::InvalidInput(error.to_string()))?,
            );
        }
        sizing.push(temporary);
    }
    product_measure(&sizing)
}
